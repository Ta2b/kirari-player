"""Lecture hors ligne du SplitProto CUDA de PJRT (ExecutableAndOptionsProto → GpuExecutableProto).

Les champs lus suivent xla/util/split_proto, xla/service/gpu/gpu_executable.proto et
xla/service/hlo.proto. Le module .pb extrait conserve tous les détails et les littéraux.
"""

import ctypes
from ctypes.util import find_library
from functools import cache
from io import BytesIO
import struct


# RecordWriter XLA utilise des chunks Riegeli « simple » bruts ou Snappy. Si le module
# Riegeli est installé, utiliser son lecteur complet (contrôle aussi les sommes HighwayHash).
SIGNATURE = bytes.fromhex("83af70d10d884a3f00000000000000004000000000000000"
                          "91bac23c9287e1a90000000000000000e19f13c0e9b1c372"
                          "73000000000000000000000000000000")


def varint(data, pos):
    value = 0
    for shift in range(0, 70, 7):
        if pos >= len(data):
            break
        byte = data[pos]
        pos += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, pos
    raise ValueError("varint tronqué ou trop grand")


def fields(data):
    """Champs du protobuf gardés sous forme de vues, y compris les littéraux volumineux."""
    data = memoryview(data)
    pos = 0
    while pos < len(data):
        tag, pos = varint(data, pos)
        wire = tag & 7
        if not tag >> 3 or wire not in (0, 1, 2, 5):
            raise ValueError("champ protobuf inattendu")
        if wire == 0:
            value, pos = varint(data, pos)
        else:
            if wire == 2:
                size, pos = varint(data, pos)
            else:
                size = 8 if wire == 1 else 4
            if size > len(data) - pos:
                raise ValueError("champ protobuf tronqué")
            value = data[pos:pos + size]
            pos += size
        yield tag >> 3, value


@cache
def snappy():
    name = find_library("snappy")
    if not name:
        raise ValueError("le cache CUDA compressé nécessite libsnappy ou le module Python riegeli")
    lib = ctypes.CDLL(name)
    lib.snappy_uncompress.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p,
                                      ctypes.POINTER(ctypes.c_size_t)]
    lib.snappy_uncompress.restype = ctypes.c_int
    return lib


def uncompress(stream, limit):
    size, start = varint(stream, 0)
    encoded_size, _ = varint(stream, start)
    if size != encoded_size or size > limit or size > 64 * (len(stream) - start):
        raise ValueError("taille Snappy incohérente")
    result = ctypes.create_string_buffer(size)
    length = ctypes.c_size_t(size)
    if snappy().snappy_uncompress(stream[start:], len(stream) - start, result, ctypes.byref(length)) or length.value != size:
        raise ValueError("données Snappy invalides")
    return result.raw


def records(data):
    try:
        from riegeli import RecordReader
    except ImportError:
        pass
    else:
        with RecordReader(BytesIO(data)) as reader:
            yield from reader.read_records()
        return
    if not data.startswith(SIGNATURE):
        raise ValueError("signature Riegeli du cache CUDA absente")
    # Chaque bloc physique de 64 Kio commence par un en-tête de navigation de 24 octets.
    raw = b"".join(data[i + 24:i + 65536] for i in range(0, len(data), 65536))
    pos = 40  # chunk de signature, dont l'en-tête physique a déjà été retiré
    while pos < len(raw):
        if len(raw) - pos < 40:
            raise ValueError("en-tête Riegeli tronqué")
        _, size, _, kind_and_count, decoded = struct.unpack_from("<5Q", raw, pos)
        count = kind_and_count >> 8
        pos += 40
        if kind_and_count & 255 != ord('r') or not (2 <= size <= len(raw) - pos):
            raise ValueError("chunk Riegeli non pris en charge ou tronqué")
        codec = raw[pos]
        end = pos + size
        sizes_length, start = varint(raw, pos + 1)
        if sizes_length > end - start:
            raise ValueError("table des tailles Riegeli tronquée")
        sizes = raw[start:start + sizes_length]
        values = raw[start + sizes_length:end]
        if codec == ord('s'):
            sizes = uncompress(sizes, 10 * count)
            values = uncompress(values, decoded)
        elif codec != 0:
            raise ValueError("ce codec requiert le module Python riegeli")
        if len(values) != decoded or len(sizes) < count:
            raise ValueError("nombre ou taille des enregistrements Riegeli incohérents")
        offset = cursor = 0
        for _ in range(count):
            width, cursor = varint(sizes, cursor)
            if width > decoded - offset:
                raise ValueError("enregistrement Riegeli tronqué")
            yield values[offset:offset + width]
            offset += width
        if cursor != len(sizes) or offset != decoded:
            raise ValueError("octets Riegeli non attribués")
        pos = end


def split_records(data, message_type):
    """Suit le manifeste XLA pour distinguer données brutes et fragments protobuf à fusionner."""
    stream = records(data)
    manifest = next(stream, None)
    if manifest is None:
        raise ValueError("manifeste SplitProto absent")
    layout = []
    declared = None
    for tag, value in fields(manifest):
        if tag == 1:
            declared = bytes(value).decode()
        elif tag == 2:
            layout.append(value)
    if declared != message_type:
        raise ValueError(f"manifeste {declared!r}, attendu {message_type!r}")
    for spec, record in zip(layout, stream, strict=True):
        desc = dict(fields(spec))  # xla.Record dans split_proto.proto
        if 2 in desc:
            yield 0, record  # ProtoMergeRecord
            continue
        if 3 not in desc:
            raise ValueError("opération inconnue dans le manifeste SplitProto CUDA")
        override = list(fields(desc[3]))
        paths = [dict(fields(part)) for key, part in override if key == 1]
        if (len(paths) != 1 or paths[0].keys() != {1}
                or not any(key == 2 and kind == 1 for key, kind in override)):
            raise ValueError("champ imbriqué ou type inattendu dans le manifeste SplitProto CUDA")
        yield paths[0][1], record


def executable_fields(path):
    """Reconstitue les champs du GpuExecutableProto sérialisé par PJRT."""
    inner = None
    for field, part in split_records(path.read_bytes(), "xla.ExecutableAndOptionsProto"):
        if field == 1:
            inner = part
        elif field == 0:
            for tag, value in fields(part):
                if tag == 1:
                    inner = bytes(value)
    if inner is None:
        raise ValueError(f"{path} ne contient aucun exécutable sérialisé")
    for field, part in split_records(inner, "xla.gpu.GpuExecutableProto"):
        if field == 0:
            yield from fields(part)
        else:
            yield field, part


def extract(path):
    # Les merge records protobuf concatènent les sous-messages. Les littéraux, formes et
    # configurations dédupliquées restent dans les octets HloModuleProto d'origine.
    modules = []
    for tag, config in executable_fields(path):
        if tag == 1:
            modules.extend(value for key, value in fields(config) if key == 1)
    if not modules:
        raise ValueError(f"HloModuleProto absent de {path} (embed_hlo_module)")
    return b''.join(modules)


def cuda_cubins(path):
    """CUBIN et symbole des CustomKernelThunk de l'ENTRY HLO."""
    cuda = False
    for tag, value in executable_fields(path):
        if tag == 6:
            cuda = any(key == 1 for key, _ in fields(value))
        if tag != 13:
            continue
        thunk = dict(fields(value))
        if 36 not in thunk:
            continue
        kernel = dict(fields(thunk[36])).get(3, b'')
        loader = dict(fields(kernel)).get(2, b'')
        spec = dict(fields(loader))
        if 2 not in spec:  # KernelLoaderSpec peut aussi contenir du PTX ou un symbole hôte.
            continue
        cubin = dict(fields(spec[2])).get(1, b'')
        symbol = bytes(spec.get(4, b'')).decode()
        if not symbol or bytes(cubin[:4]) != b'\x7fELF':
            raise ValueError(f"CUBIN ou nom de noyau CUDA invalide dans {path}")
        info = dict(fields(thunk.get(1, b'')))
        yield bytes(info.get(1, b'')).decode(), symbol, cubin
    if not cuda:
        raise ValueError(f"{path} ne déclare pas de cible CUDA")


def instructions(module):
    """Livre les opcodes, cibles externes et configurations HLO, en résolvant la table des payloads."""
    pieces = list(fields(module))
    payloads = [value for key, value in pieces if key == 22]
    for key, computation in pieces:
        if key != 3:
            continue
        for tag, item in fields(computation):
            if tag != 2:
                continue
            inst = dict(fields(item))
            if not inst.get(2):
                raise ValueError("instruction sans opcode dans le HLO embarqué")
            opcode = bytes(inst[2]).decode()
            config = inst.get(43, b'')
            if ref := inst.get(99):
                payload = dict(fields(ref))
                if 2 in payload:
                    if not 0 <= payload[2] < len(payloads):
                        raise ValueError("indice de backend_config_payload hors limites")
                    config = payloads[payload[2]]
                elif 1 in payload:
                    config = payload[1]
                else:
                    raise ValueError("backend_config_payload vide")
            yield opcode, bytes(inst.get(28, b'')).decode(), bytes(inst.get(11, b'')).decode(), bytes(config)

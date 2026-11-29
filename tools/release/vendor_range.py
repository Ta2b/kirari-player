"""Lecture bornée d'une plage HTTP ; une réponse entière n'est jamais lue."""
import re

MAX_RANGE = 8 * 1024 * 1024


def read_response(response, first, last, total=None):
    length = last - first + 1
    if first < 0 or not 0 < length <= MAX_RANGE:
        raise ValueError("plage HTTP hors limites")
    if response.status != 206:
        raise ValueError(f"réponse {response.status} à une demande de plage")
    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
    if not match:
        raise ValueError("Content-Range absent ou invalide")
    a, b, size = map(int, match.groups())
    if (a, b) != (first, last) or last >= size or (total is not None and size != total):
        raise ValueError("Content-Range ne correspond pas à la demande")
    if response.headers.get("Content-Length") != str(length):
        raise ValueError("Content-Length ne correspond pas à la plage")
    data = response.read(length + 1)
    if len(data) != length:
        raise ValueError("longueur du corps HTTP différente de la plage")
    return data

"""Allocations et copies explicites du GpuExecutableProto de la couche, hors chronométrage."""

from pjrt_hlo import executable_fields, fields


def copies(data, scope, result):
    # xla/backends/gpu/runtime/thunk.proto et copy_thunk.proto de la révision du SDK.
    thunk = dict(fields(data))
    annotation = dict(fields(thunk.get(1, b""))).get(1, b"")
    name = bytes(annotation).decode(errors="replace")
    if 7 in thunk:  # WhileThunk
        loop = dict(fields(thunk[7]))
        result["loops"].append({"name": name, "trip_count": loop.get(4)})
        for key, branch in ((2, "condition"), (3, "body")):
            for tag, nested in fields(loop.get(key, b"")):
                if tag == 1:
                    copies(nested, scope + "/" + branch, result)
    elif 2 in thunk:  # SequentialThunk
        for tag, nested in fields(thunk[2]):
            if tag == 1:
                copies(nested, scope, result)
    elif 6 in thunk:  # ConditionalThunk
        for tag, branch in fields(thunk[6]):
            if tag == 2:
                for key, nested in fields(branch):
                    if key == 1:
                        copies(nested, scope + "/branch", result)
    for tag in (3, 4, 5, 13):
        if tag in thunk:
            msg = dict(fields(thunk[tag]))
            if tag != 3:
                msg = dict(fields(msg[1]))
            result["explicit_copies"].append({"scope": scope, "name": name, "bytes": msg.get(3, 0)})


def inspect_memory(path):
    result = {"allocations": [], "output_allocations": [], "loops": [], "explicit_copies": []}
    for tag, message in executable_fields(path):
        if tag == 10:
            for key, value in fields(message):  # GpuExecutableProto.RepeatedBufferAllocations
                if key != 1:
                    continue
                a = dict(fields(value))
                result["allocations"].append({"id": a.get(1, 0), "bytes": a.get(2, 0),
                                              "parameter": bool(a.get(5)), "live_out": bool(a.get(7)),
                                              "constant": bool(a.get(12))})
        elif tag == 11:
            info = dict(fields(message)).get(2, b"")
            result["output_allocations"].append(dict(fields(info)).get(1, 0))
        elif tag == 13:
            copies(message, "entry", result)
    return result

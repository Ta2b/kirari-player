"""Assemble the exact tested cases; preserve original CTest XMLs and the isolated e2e retry."""
import argparse
import copy
from pathlib import Path
import xml.etree.ElementTree as ET


def cases(file):
    result = list(ET.parse(file).getroot().iter("testcase"))
    assert len({c.get("name") for c in result}) == len(result)
    return result


def failed(case):
    return case.find("failure") is not None or case.find("error") is not None or case.get("status") == "fail"


def skipped(case):
    return case.find("skipped") is not None or case.get("status") == "notrun"


def write(file, rows):
    root = ET.Element("testsuite", tests=str(len(rows)), failures=str(sum(map(failed, rows))),
                      skipped=str(sum(map(skipped, rows))))
    root.extend(copy.deepcopy(rows))
    ET.ElementTree(root).write(file, encoding="utf-8", xml_declaration=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    ordinary = cases(args.folder / "ordinary.xml")
    nvidia = cases(args.folder / "hardware.xml")
    e2e, = cases(args.folder / "e2e-isolated.xml")
    hw_from_ordinary = [c for c in ordinary if c.get("name").startswith(("gpu: kirari_", "models: kirari_"))]
    replaced, = [c for c in ordinary if failed(c)]
    assert replaced.get("name") == e2e.get("name") == "e2e: lecture de bout en bout et scénarios de recette"
    assert not failed(e2e) and not skipped(e2e)
    assert "action : pause" in "".join(replaced.itertext())
    ordinary = [e2e if c == replaced else c for c in ordinary if c not in hw_from_ordinary]
    hardware = [*nvidia, *hw_from_ordinary]
    assert len(ordinary) == 2665 and len(hardware) == 17
    assert len({c.get("name") for c in hardware}) == len(hardware)
    assert not any(map(failed, ordinary + hardware))
    write(args.folder / "ordinary-qualified.xml", ordinary)
    write(args.folder / "hardware-all.xml", hardware)
    print(f"ordinary {len(ordinary)} cases / {sum(map(skipped, ordinary))} skips; "
          f"hardware {len(hardware)} cases / {sum(map(skipped, hardware))} skips; 0 failures; "
          "e2e retry used because original log records an unsolicited pause")


if __name__ == "__main__":
    main()

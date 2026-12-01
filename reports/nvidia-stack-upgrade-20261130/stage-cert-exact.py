"""Stage privé du candidat certifié 11.5; ne modifie pas les preuves du témoin."""
import importlib.util
from pathlib import Path


spec = importlib.util.spec_from_file_location('stage_local_exact', Path(__file__).with_name('stage-local-exact.py'))
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)
name = 'kirari_backend_tensorrt.so'
stage.BINARIES[name] = (stage.BINARIES[name][0],
                        'bf9eff907b8440cbc9fdc20e1b686a55f6cd0ec3add5735640282288adc41dd4')
if __name__ == '__main__':
    stage.main()

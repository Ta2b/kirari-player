import hashlib
from pathlib import Path
import tempfile
import unittest

from probe import validate_source, validate_contract


class TestPreflight(unittest.TestCase):
    def test_source_requires_exact_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'model.onnx';p.write_bytes(b'exact')
            sha=hashlib.sha256(b'exact').hexdigest()
            self.assertEqual(validate_source(p,sha),b'exact')
            p.write_bytes(b'other')
            with self.assertRaisesRegex(RuntimeError,'SHA'):
                validate_source(p,sha)

    def test_rejects_wrong_dtype_or_shape(self):
        ref={'frames':{'shape':[1,6,1152,1920],'dtype':'HALF'}}
        validate_contract(ref,ref)
        for changed in ({'frames':{'shape':[1,6,1152,1920],'dtype':'FLOAT'}},
                        {'frames':{'shape':[1,6,576,960],'dtype':'HALF'}},{}):
            with self.assertRaisesRegex(RuntimeError,'contrat'):
                validate_contract(changed,ref)


if __name__=='__main__':unittest.main()

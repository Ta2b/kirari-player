import unittest

from infer import validate_engine_contract


class TestEngineContract(unittest.TestCase):
    def test_requires_linear_device_half_and_correct_mode(self):
        expected={'frames':{'shape':[1,6,1152,1920],'dtype':'HALF'}}
        actual={'frames':{**expected['frames'],'format':'LINEAR','location':'DEVICE','mode':'INPUT'}}
        validate_engine_contract(actual,expected)
        for k,v in (('format','HWC8'),('location','HOST'),('mode','OUTPUT'),('dtype','FLOAT')):
            changed={'frames':{**actual['frames'],k:v}}
            with self.assertRaisesRegex(RuntimeError,'contrat'):
                validate_engine_contract(changed,expected)


if __name__=='__main__':unittest.main()

"""Fast tests for the independent checks and input conventions."""
import tempfile
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from netCDF4 import Dataset

from masks.disk15 import valid_ir, valid_mw, generate_split
from pmf.argo import read_profiles, match, scores
from pmf.metrics import ROOT, daily_row, summarize


class Reproduction(unittest.TestCase):
    def test_masks_and_qc(self):
        x = np.ones(5)
        np.testing.assert_array_equal(valid_ir(x, np.array([5,4,5,5,5]), np.array([0,0,512,2,16384])),
                                      [True, False, False, False, False])
        np.testing.assert_array_equal(valid_mw(x, np.array([1,1,2,3,-128]), np.array([np.nan,1,0,0,0])),
                                      [True, False, False, False, False])
        # A target count of three lies midway between the central pixel and five pixels.
        v = np.ones((4, 5), dtype=bool)
        r2, role = generate_split(v, 1, 2)
        self.assertEqual((r2, int((role == 2).sum())), (0, 1))

    def test_intervals(self):
        y = np.array([1., 2., 3., 4.])
        result = daily_row("2024-01-01", "all", y, y, y-1, y+1)
        self.assertEqual(result["covered"], 4)
        self.assertAlmostEqual(result["ssim"], 1.)
        self.assertGreater(result["sum_crps"], 0.)

    def test_annual(self):
        d = pd.read_csv(ROOT/"reference/disk15_daily.csv", float_precision="round_trip")
        s = summarize(d)
        self.assertEqual(s.n.tolist(), [4322729, 1946759, 2090059, 285911])
        np.testing.assert_allclose(s.iloc[0, 3:].to_numpy(float),
            [.49561230, .32865329, .91606350, 38.13835828, 91.22466386, 1.48451403, .24466319],
            atol=1e-7, rtol=0)

    def test_float_bootstrap(self):
        b = pd.read_csv(ROOT/"reference/argo_float_totals.csv", float_precision="round_trip")
        self.assertEqual((len(b), int(b.n.sum())), (50, 692))
        a = scores(b)
        self.assertAlmostEqual(a.estimate.iloc[0], .69049124, places=7)
        np.testing.assert_allclose(a.iloc[0, 2:].to_numpy(float), [.53494423, .82639485], atol=1e-7)

    def test_argo_reader(self):
        # Two synthetic profiles. One fails position QC. Use adjusted pressure but raw temperature.
        with tempfile.TemporaryDirectory() as tmp:
            with np.load(ROOT/"masks/fixed_masks.npz") as z:
                y, x = np.argwhere(z["split_role"][0] == 2)[0]
                lat, lon = float(z["latitude"][y]), float(z["longitude"][x])
            with Dataset(str(Path(tmp)/"sample.nc"),"w") as f:
                f.createDimension("p", 2)
                f.createDimension("l", 3)
                f.createDimension("k", 2)
                f.createDimension("a", 4)
                f.createDimension("b", 7)

                def put(k, code, dims, arr):
                    var = f.createVariable(k, code, tuple(dims))
                    var[:] = arr
                    return var
                put("LATITUDE","f8","p",[lat,lat])
                put("LONGITUDE","f8","p",[lon,lon])
                put("JULD","f8","p",[.25,.55]).units="days since 2024-01-01 00:00:00"
                put("CYCLE_NUMBER","i4","p",[10,11])
                put("PLATFORM_NUMBER","S1","pb",np.array([list("1234567")]*2,dtype="S1"))
                for key,s in [("JULD_QC","11"),("POSITION_QC","14"),("DIRECTION","AA"),("DATA_MODE","DD")]:
                    put(key, "S1","p",np.array(list(s),dtype="S1"))
                put("PARAMETER_DATA_MODE","S1","pk",np.array([list("DR")]*2,dtype="S1"))
                put("STATION_PARAMETERS","S1","pka",np.array([[list("PRES"),list("TEMP")]]*2,dtype="S1"))
                put("PRES_ADJUSTED","f4","pl",[[0,3,8]]*2)
                put("TEMP","f4","pl",[[22,21,19]]*2)
                for key, flags in [("PRES_ADJUSTED_QC","111"),("TEMP_QC","421")]:
                    put(key,"S1","pl",np.array([list(flags)]*2,dtype="S1"))
            profiles = pd.DataFrame(read_profiles(tmp))
            self.assertEqual(len(profiles),1)
            hits = match(profiles)
            self.assertEqual((len(hits),hits.reference_temperature_C.iloc[0],hits.role.iloc[0]), (1,21.,2))


if __name__ == "__main__":
    unittest.main()

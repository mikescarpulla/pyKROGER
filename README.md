# pyKROGER

Python version of **KROGER**, the defect-concentration program of Mike
Scarpulla's group (University of Utah).  The MATLAB original is at
[github.com/mikescarpulla/KROGER](https://github.com/mikescarpulla/KROGER).

The repository holds two versions, each in its own folder:

| folder | version |
| --- | --- |
| [`pyKROGER_v2.0`](pyKROGER_v2.0) | **pyKROGER 2.0** (tag `v2.0`): port of the current MATLAB KROGER - KROGER.EQ, KROGER.FQ, loops, the kinetic codes KROGER.DK, KROGER.SQ and KROGER.D3RP1D, and the KROGER windows, checked against the MATLAB code.  Use this one. |
| [`pyKROGER_v1`](pyKROGER_v1) | pyKROGER v1: the first Python port (Jacob and Tian, February 2026), kept as it was. |

Start with [`pyKROGER_v2.0/README.md`](pyKROGER_v2.0/README.md):

```
cd pyKROGER_v2.0
pip install -e .[mat,test]
python -m pykroger.gui          # the KROGER windows
pytest                          # the tests
```

The G thermochemistry functions (`G_O2_gv`, `G_Ga2O3_ls`, ...) hold
copyrighted data and are **not** in this repository.  Keep them in a folder
`G_thermo_local` next to the two version folders (git ignores it); see the
2.0 README.

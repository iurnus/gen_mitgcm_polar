#!/usr/bin/env python3
"""
Run make_mitgcm_ic_ps.py for several dates.

For each date it reads  <glorys-dir>/CMEMS_SO_<YYYY-MM-DD>.nc  and writes
<outdir>/<YYYY-MM-DD>/{T,S,U,V,Eta}_init.bin (+ data_snippet.txt, ic_report.txt, ic_check.png).
Dates with no GLORYS file are skipped and listed at the end, unless --download is given:
then the missing GLORYS day is downloaded first (same request as save_glorys/download.py;
needs `pip install copernicusmarine` and `copernicusmarine login`).

usage (from the repository folder):
  python3 scripts/make_mitgcm_ic_multi.py --start 2016-01-01 --end 2016-12-31 --monthly --download
  python3 scripts/make_mitgcm_ic_multi.py --start 2016-01-01 --end 2016-01-31 --step 1
  python3 scripts/make_mitgcm_ic_multi.py --start 2016-01-01 --end 2016-12-31 --monthly
  python3 scripts/make_mitgcm_ic_multi.py --dates 2016-01-01 2016-07-01 2017-01-01
"""
import argparse
import os
import subprocess
import sys
from datetime import date, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))


def download_glorys(ds, glorys_dir, fname):
    """One GLORYS12 daily mean, all longitudes, 80S-23S (as save_glorys/download.py)."""
    import copernicusmarine
    copernicusmarine.subset(
        dataset_id="cmems_mod_glo_phy_my_0.083deg_P1D-m",
        variables=["bottomT", "mlotst", "siconc", "sithick", "so", "thetao",
                   "uo", "usi", "vo", "vsi", "zos"],
        minimum_longitude=-180,
        maximum_longitude=179.9166717529297,
        minimum_latitude=-80,
        maximum_latitude=-23,
        start_datetime=f"{ds}T00:00:00",
        end_datetime=f"{ds}T00:00:00",
        minimum_depth=0.49402499198913574,
        maximum_depth=5727.9,
        output_directory=glorys_dir,
        output_filename=fname,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", help="first date, YYYY-MM-DD")
    ap.add_argument("--end", help="last date (inclusive), YYYY-MM-DD")
    ap.add_argument("--step", type=int, default=1, help="days between dates (default 1)")
    ap.add_argument("--monthly", action="store_true",
                    help="use the 1st day of each month between --start and --end (ignores --step)")
    ap.add_argument("--dates", nargs="+", help="explicit list of dates instead of --start/--end")
    ap.add_argument("--glorys-dir", default="save_glorys")
    ap.add_argument("--pattern", default="CMEMS_SO_{date}.nc", help="GLORYS file name; {date} = YYYY-MM-DD")
    ap.add_argument("--geo", default="geo_em.d01.nc")
    ap.add_argument("--data", default="data")
    ap.add_argument("--bathy", default="grid/bathy_antarctic60km_wrfmask.bin")
    ap.add_argument("--outdir", default="ic_obcs/ic_multi")
    ap.add_argument("--prec", type=int, choices=[32, 64], default=32)
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--download", action="store_true",
                    help="download missing GLORYS days with copernicusmarine before processing")
    ap.add_argument("--delete-glorys", action="store_true",
                    help="delete each GLORYS file after its IC is written successfully (~3 GB/day)")
    a = ap.parse_args()

    if a.dates:
        dates = [date.fromisoformat(d) for d in a.dates]
    elif a.start and a.end:
        d0, d1 = date.fromisoformat(a.start), date.fromisoformat(a.end)
        if a.monthly:
            # 1st of every month within [start, end]
            y, m = d0.year, d0.month
            if d0.day != 1:                                   # start mid-month -> next 1st
                y, m = (y + 1, 1) if m == 12 else (y, m + 1)
            dates = []
            while date(y, m, 1) <= d1:
                dates.append(date(y, m, 1))
                y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        else:
            dates = [d0 + timedelta(days=i) for i in range(0, (d1 - d0).days + 1, a.step)]
    else:
        ap.error("give --start and --end, or --dates")

    done, missing, failed = [], [], []
    for d in dates:
        ds = d.isoformat()
        fname = a.pattern.format(date=ds)
        nc = os.path.join(a.glorys_dir, fname)
        if not os.path.exists(nc) and a.download:
            print(f"\n[{ds}] downloading GLORYS -> {nc}", flush=True)
            os.makedirs(a.glorys_dir, exist_ok=True)
            try:
                download_glorys(ds, a.glorys_dir, fname)
            except ImportError:
                sys.exit("copernicusmarine is not installed: pip install copernicusmarine")
            except Exception as e:
                print(f"[{ds}] download failed: {e}")
                failed.append(ds)
                continue
        if not os.path.exists(nc):
            print(f"[{ds}] skip: {nc} not found")
            missing.append(ds)
            continue
        cmd = [sys.executable, os.path.join(HERE, "make_mitgcm_ic_ps.py"), nc, a.geo,
               "--data", a.data, "--bathy", a.bathy, "--prec", str(a.prec),
               "--outdir", os.path.join(a.outdir, ds)]
        if a.no_plot:
            cmd.append("--no-plot")
        print(f"\n[{ds}] " + " ".join(cmd), flush=True)
        if subprocess.run(cmd).returncode == 0:
            done.append(ds)
            if a.delete_glorys:
                os.remove(nc)
        else:
            failed.append(ds)

    print(f"\ndone {len(done)}, missing GLORYS {len(missing)}, failed {len(failed)}")
    if missing:
        print("missing:", " ".join(missing))
    if failed:
        print("failed: ", " ".join(failed))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

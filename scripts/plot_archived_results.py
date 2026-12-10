from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
from longad.plotting import plot_archive
p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();plot_archive(Path(__file__).resolve().parents[1],a.output)

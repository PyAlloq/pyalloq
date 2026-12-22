# Does 1/N still beat optimized portfolios?

Code for the Tolveon article [We reran the famous 1/N portfolio study with 22 more years of data](https://tolveon.com/research/one-over-n-replication).

It replicates part of DeMiguel, Garlappi and Uppal (2009) on Kenneth French industry portfolios and extends the test to October 2026.

```bash
pip install pyalloq==0.1.30 matplotlib
python snippet.py                      # the short version shown in the article
python replicate_1n.py --out results   # every strategy, both datasets
python charts.py --results results     # the charts
```

The data downloads from the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) on the first run. The library is revised over time, so your numbers can differ slightly.

Research and education only. This is not investment advice.

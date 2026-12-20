# Live demo

Open https://marwan19-saber-crack-measurement.static.hf.space and drop in a concrete photo
(JPEG or PNG, up to 25 MB). The page shows the cracks in red, every stage, the measurements and
the severity class. It runs the same `src/` code in the browser with Pyodide.

- Page source: `bonus/deployment/index.html`, built by `bonus/deployment/build_space.py`
- Example photos: `examples/`
- Command line: `python -m src.run_pipeline --image photo.jpg --out out/`

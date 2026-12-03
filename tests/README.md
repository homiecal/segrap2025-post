Run the post's reproduction tests from the repository root after setting up the nnU-Net fork.

```bash
uv run --with openpyxl python -m unittest discover -s tests
```

These tests cover the experiment trainers, checkpoint reconstruction, surface metrics, and the tools used to inspect and summarize results.

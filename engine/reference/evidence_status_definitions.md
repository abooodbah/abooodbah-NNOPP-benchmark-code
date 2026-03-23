# Evidence Status Definitions

The deterministic engine uses three evidence-status labels:

- `observed`: all required deterministic fields for the criterion are present
- `partial`: some required fields are present, but the criterion cannot be completed cleanly
- `unavailable`: no usable deterministic evidence is present

These labels are safety guards, not quality judgments. Missing power data, incomplete scale ladders, or absent criterion slots must remain missing rather than being converted into proxy scores.

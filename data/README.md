# Data

Data is downloaded automatically by `PyTDC` on first run -- nothing to
download by hand.

```python
from tdc.single_pred import ADME
data = ADME(name='Caco2_Wang')
split = data.get_split(method='scaffold')
```

The first run saves files into this folder (`data/`). This folder is in
`.gitignore` -- don't commit raw data to the repo, only the code that
downloads it.

## Endpoints used in this project

| Endpoint | TDC name | Type |
|---|---|---|
| Caco-2 (Wang) | `Caco2_Wang` | regression |
| Lipophilicity (AstraZeneca) | `Lipophilicity_AstraZeneca` | regression |
| hERG | `hERG` | classification |
| CYP2D6 (Veith) | `CYP2D6_Veith` | classification |

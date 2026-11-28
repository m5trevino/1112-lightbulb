# 1112 King Rd Forensic Audio Analysis

Forensic audio cross-check using VGGish + BEATs + LAION-CLAP. Every number on the site was printed by code in the clean rerun of 2026-11-28; see `artifacts/2026-11-28-verified-rerun/`.

## Models Used
- **VGGish** (Google 2017) - Raw acoustic salience (128-dim embeddings)
- **BEATs** (Microsoft 2022) - 768-dim transformer embeddings (flat on these clips)
- **LAION-CLAP** (LAION-AI 2023) - Zero-shot semantic matching (contrastive audio-text)

## Site Structure
- `/` - Summary, ranked events, method & provenance
- `/evidence` - The five events
- `/triangulation` - Model cross-check (VGGish / BEATs / CLAP readouts)
- `/verified/` - Raw rerun logs, plots and BEATs CSV

## Build
```bash
npm install
npm run build
```

Deploys to Netlify automatically on push to main.

import pandas as pd
from pathlib import Path

# Tentukan path file
ofi1_path = Path('execution_research/data/ofi_15min_2021-01-01_2024-12-31.csv')
ofi2_path = Path('data/raw/ofi_15min_2025-10-01_2026-04-13.csv')
output_path = Path('execution_research/data/ofi_15min_2021-01-01_2026-04-13.csv')

# Baca kedua file
ofi1 = pd.read_csv(ofi1_path, parse_dates=['timestamp'])
ofi2 = pd.read_csv(ofi2_path, parse_dates=['timestamp'])

# Gabung, dedup
combined = pd.concat([ofi1, ofi2], ignore_index=True)
combined = combined.drop_duplicates(subset='timestamp', keep='last').sort_values('timestamp')
combined.to_csv(output_path, index=False)
print(f"Total rows: {len(combined)}")
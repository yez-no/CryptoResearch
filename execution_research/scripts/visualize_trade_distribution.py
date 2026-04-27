"""Visualisasi interaktif distribusi trade (signal changes) dari 2021 ke 2026."""

from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SIGNAL_FILE = PROJECT_ROOT / "execution_research" / "results" / "daily_execution_signals.csv"
OUTPUT_HTML = PROJECT_ROOT / "execution_research" / "results" / "trade_distribution_dashboard.html"

def main():
    if not SIGNAL_FILE.exists():
        print(f"File sinyal tidak ditemukan: {SIGNAL_FILE}")
        return

    # 1. Baca data
    df = pd.read_csv(SIGNAL_FILE, parse_dates=["timestamp"])
    print(f"Total baris: {len(df)}")
    print(f"Rentang waktu: {df['timestamp'].min()} s/d {df['timestamp'].max()}")

    # 2. Tandai perubahan sinyal (trade)
    df["signal_change"] = df["combined_signal"].diff().fillna(0) != 0
    df.loc[0, "signal_change"] = df.loc[0, "combined_signal"] != 0

    trades = df[df["signal_change"]].copy()
    trades["month"] = trades["timestamp"].dt.to_period("M").astype(str)
    trades["quarter"] = trades["timestamp"].dt.to_period("Q").astype(str)

    # 3. Agregasi bulanan
    monthly = trades.groupby("month").agg(
        total_trades=("signal_change", "sum"),
        long_entries=("combined_signal", lambda x: (x == 1).sum()),
        short_entries=("combined_signal", lambda x: (x == -1).sum()),
    ).reset_index()

    # 4. Agregasi kuartalan
    quarterly = trades.groupby("quarter").agg(
        total_trades=("signal_change", "sum"),
        long_entries=("combined_signal", lambda x: (x == 1).sum()),
        short_entries=("combined_signal", lambda x: (x == -1).sum()),
    ).reset_index()

    # 5. Build interactive dashboard
    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=(
            "Total Trade per Bulan",
            "Long vs Short Entries per Bulan",
            "Distribusi Kuartalan (Long vs Short)"
        ),
        vertical_spacing=0.12
    )

    # Grafik 1: Total trade bulanan
    fig.add_trace(
        go.Bar(
            x=monthly["month"], y=monthly["total_trades"],
            name="Total Trades", marker_color="steelblue",
            hovertemplate="Bulan: %{x}<br>Total: %{y}<extra></extra>"
        ),
        row=1, col=1
    )

    # Grafik 2: Long vs Short bulanan
    fig.add_trace(
        go.Scatter(
            x=monthly["month"], y=monthly["long_entries"],
            mode="lines+markers", name="Long Entries",
            line=dict(color="green", width=1.5), marker=dict(size=4),
            hovertemplate="Bulan: %{x}<br>Long: %{y}<extra></extra>"
        ),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=monthly["month"], y=monthly["short_entries"],
            mode="lines+markers", name="Short Entries",
            line=dict(color="red", width=1.5), marker=dict(size=4),
            hovertemplate="Bulan: %{x}<br>Short: %{y}<extra></extra>"
        ),
        row=2, col=1
    )

    # Grafik 3: Stacked bar kuartalan
    fig.add_trace(
        go.Bar(
            x=quarterly["quarter"], y=quarterly["long_entries"],
            name="Long (Kuartal)", marker_color="green",
            hovertemplate="Kuartal: %{x}<br>Long: %{y}<extra></extra>"
        ),
        row=3, col=1
    )
    fig.add_trace(
        go.Bar(
            x=quarterly["quarter"], y=quarterly["short_entries"],
            name="Short (Kuartal)", marker_color="red",
            hovertemplate="Kuartal: %{x}<br>Short: %{y}<extra></extra>"
        ),
        row=3, col=1
    )

    # Layout
    fig.update_layout(
        title_text="Distribusi Perubahan Sinyal (Trade) — Baseline + Mean Reversion",
        height=900,
        hovermode="x unified",
        barmode="stack",
        showlegend=True
    )

    # Simpan sebagai HTML interaktif
    fig.write_html(OUTPUT_HTML)
    print(f"Dashboard interaktif disimpan di: {OUTPUT_HTML}")

    # Buka di browser
    import webbrowser
    webbrowser.open(str(OUTPUT_HTML))

if __name__ == "__main__":
    main()
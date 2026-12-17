import os
import pandas as pd


def main():
    os.makedirs("results", exist_ok=True)
    df = pd.read_csv("results/events.csv")

    lines = [
        "PW5 Seismic Event Report",
        "========================",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{r['event']}: tP={r['tP_s']} s, tS={r['tS_s']} s, dt={r['dt_s']} s, "
            f"R={r['R_km']} km, origin_time={r['origin_time_s']} s, "
            f"PGV={r['PGV_cms']} cm/s, M={r['M']}"
        )

    closer_row = df.loc[df["R_km"].idxmin()]
    stronger_row = df.loc[df["M"].idxmax()]

    lines.append(f"Closer earthquake: {closer_row['event']} (R={closer_row['R_km']} km)")
    lines.append(f"Stronger earthquake: {stronger_row['event']} (M={stronger_row['M']})")

    with open("results/report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

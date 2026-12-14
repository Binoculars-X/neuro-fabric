"""
plot_loss.py — NeuroFabric training log plotter
Usage:
    python plot_loss.py <log_file> [--title "Title"] [--out output.png] [--bpc]

Reads a .neuro.log file produced by Neuro.Attention.TrainApp.
The log must contain a '#DATA' marker line followed by a column-header line.
All lines before '#DATA' (version info, dataset info) are skipped automatically.

Columns parsed (by header name, case-insensitive):
    Samples, Train Loss, Eval Loss, BPC, Accuracy, ms/sample, LR

Plots:
    - Eval Loss  (always)
    - Train Loss (always)
    - BPC        (if --bpc flag is given, on a secondary y-axis)
"""

import argparse
import re
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


def parse_log(path):
    """
    Parse a .neuro.log file.
    Skips all lines until '#DATA' marker, then reads the header, then data rows.
    Returns a dict of lists keyed by lowercased column name.
    Commas in numbers (e.g. '1,000') are stripped before parsing.
    Also returns 'version' key with the version string from the first header line.
    """
    data = {}
    headers = []
    found_marker = False
    found_header = False
    version = ''

    encoding = 'utf-16'
    # Try utf-16 first (TrainApp writes utf-16 on Windows); fall back to utf-8
    for enc in ('utf-16', 'utf-8', 'latin-1'):
        try:
            with open(path, encoding=enc, errors='replace') as f:
                lines = f.readlines()
            break
        except Exception:
            continue

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        # First non-empty line contains the version
        if not version:
            # Extract version token: e.g. "NeuroFabric TrainApp v1.1.0+abc123  | ..."
            m = re.search(r'(v\d+\.\d+\.\d+)(?:\+([0-9a-f]{7}))', stripped)
            if m:
                version = f'{m.group(1)}+{m.group(2)}'
            else:
                m2 = re.search(r'(v\d+\.\d+\.\d+)', stripped)
                version = m2.group(1) if m2 else stripped.split('|')[0].strip()

        if not found_marker:
            if stripped == '#DATA':
                found_marker = True
            continue

        if not found_header:
            # Next non-empty, non-separator line after #DATA is the header
            if stripped.startswith('-'):
                continue
            headers = [h.strip().lower() for h in re.split(r'\s{2,}', stripped)]
            for h in headers:
                data[h] = []
            found_header = True
            continue

        # Skip separator lines
        if stripped.startswith('-'):
            continue

        # Strip commas from numbers, then split by whitespace runs
        clean = stripped.replace(',', '')
        parts = clean.split()
        if len(parts) < len(headers):
            continue
        # Try to parse first field as int (samples), rest as float
        try:
            row = [int(parts[0])] + [float(p.rstrip('%')) for p in parts[1:len(headers)]]
        except ValueError:
            continue
        for i, h in enumerate(headers):
            data[h].append(row[i])

    data['version'] = version
    return data


def plot(log_path, title=None, out_path=None, show_bpc=False):
    data = parse_log(log_path)

    if not data.get('samples'):
        print(f"ERROR: No data rows found in {log_path}")
        print("       Make sure the log contains a '#DATA' marker line.")
        return

    samples_k = [s / 1000 for s in data['samples']]
    train_loss = data.get('train loss', [])
    eval_loss  = data.get('eval loss', [])
    bpc        = data.get('bpc', [])
    version    = data.get('version', '')

    if title is None:
        title = os.path.basename(log_path)

    fig, ax1 = plt.subplots(figsize=(8, 4.5))

    ax1.plot(samples_k, train_loss, color='#e8c54a', linewidth=1.2,
             linestyle='--', label='Train loss')
    ax1.plot(samples_k, eval_loss,  color='#1f77b4', linewidth=1.8,
             label=f'Eval loss (final {eval_loss[-1]:.4f})')
    ax1.set_xlabel('Training samples (thousands)', fontsize=11)
    ax1.set_ylabel('Loss', fontsize=11)
    ax1.set_xlim(0, max(samples_k))
    ax1.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:.0f}K'))
    ax1.grid(True, alpha=0.3)

    if show_bpc and bpc:
        ax2 = ax1.twinx()
        ax2.plot(samples_k, bpc, color='#d62728', linewidth=1.2,
                 linestyle=':', label=f'BPC (final {bpc[-1]:.4f})')
        ax2.set_ylabel('BPC (bits per character)', fontsize=10, color='#d62728')
        ax2.tick_params(axis='y', labelcolor='#d62728')
        # Push BPC curve into the upper portion of the plot so it doesn't
        # overlap with the loss curves.  Reserve ~60% of the axis height below
        # the data by expanding the lower limit accordingly.
        bpc_min, bpc_max = min(bpc), max(bpc)
        bpc_span = bpc_max - bpc_min
        ax2.set_ylim(0, bpc_max * 1.3)
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines2 + lines1, labels2 + labels1, fontsize=9)
    else:
        ax1.legend(fontsize=10)

    ax1.set_title(title, fontsize=12)
    if version:
        fig.text(0.98, 0.01, version, ha='right', va='bottom', fontsize=8,
                 color='#333333', fontfamily='monospace',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='#cccccc', edgecolor='none', alpha=0.85))
    plt.tight_layout()

    if out_path is None:
        log_dir = os.path.dirname(os.path.abspath(log_path))
        out_path = os.path.join(log_dir, 'loss_curve.png')

    # Save PNG
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'Saved: {out_path}')

    # Also save PDF if output name ends with .pdf
    if out_path.endswith('.pdf'):
        pass  # already saved as pdf
    else:
        pdf_path = out_path.replace('.png', '.pdf')
        plt.savefig(pdf_path, bbox_inches='tight')
        print(f'Saved: {pdf_path}')

    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Plot NeuroFabric training loss curves.')
    parser.add_argument('log_file', help='Path to .neuro.log file')
    parser.add_argument('--title', default=None, help='Chart title')
    parser.add_argument('--out',   default=None, help='Output image path (.png or .pdf)')
    parser.add_argument('--bpc',   action='store_true', help='Also plot BPC on secondary axis')
    args = parser.parse_args()

    plot(args.log_file, title=args.title, out_path=args.out, show_bpc=args.bpc)


if __name__ == '__main__':
    main()

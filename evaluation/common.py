"""Small helpers shared by the evaluation scripts."""


def md_table(frame, floatfmt='.4f'):
    """A pandas DataFrame as a Markdown table (no extra packages needed)."""
    cols = list(frame.columns)
    fmt = lambda v: format(v, floatfmt) if isinstance(v, float) else str(v)
    lines = ['| ' + ' | '.join(map(str, cols)) + ' |', '|' + '|'.join('---' for _ in cols) + '|']
    lines += ['| ' + ' | '.join(fmt(v) for v in row) + ' |' for row in frame.itertuples(index=False)]
    return '\n'.join(lines)

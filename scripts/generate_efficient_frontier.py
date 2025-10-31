"""Generate efficient frontier analysis and SVG plot from temp.csv dataset."""

import csv
import math
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ASSETS = ['005930.KS', 'AAPL', 'NVDA']
TRADING_DAYS = 252


def read_close_prices(csv_path: Path) -> Tuple[List[datetime], Dict[str, List[float]]]:
    close_indices = {asset: None for asset in ASSETS}
    dates: List[datetime] = []
    prices: Dict[str, List[float]] = {asset: [] for asset in ASSETS}

    with csv_path.open(newline='') as handle:
        reader = csv.reader(handle)
        # skip header rows
        next(reader)
        next(reader)
        next(reader)
        for position, asset in enumerate(ASSETS, start=1):
            close_indices[asset] = position

        for row in reader:
            if not row or not row[0]:
                continue
            try:
                date = datetime.strptime(row[0], '%Y-%m-%d')
            except ValueError:
                continue
            try:
                prices_for_row = {
                    asset: float(row[close_indices[asset]])
                    for asset in ASSETS
                }
            except (ValueError, TypeError):
                continue

            dates.append(date)
            for asset in ASSETS:
                prices[asset].append(prices_for_row[asset])

    return dates, prices


def compute_log_returns(prices: Dict[str, List[float]]) -> Dict[str, List[float]]:
    returns: Dict[str, List[float]] = {asset: [] for asset in ASSETS}
    for asset in ASSETS:
        series = prices[asset]
        for i in range(1, len(series)):
            prev_price = series[i - 1]
            curr_price = series[i]
            if prev_price <= 0 or curr_price <= 0:
                raise ValueError(f"Non-positive price encountered for {asset}.")
            returns[asset].append(math.log(curr_price / prev_price))
    return returns


def annualize_mean(returns: Dict[str, List[float]]) -> List[float]:
    mu = []
    for asset in ASSETS:
        series = returns[asset]
        mu.append(sum(series) / len(series) * TRADING_DAYS)
    return mu


def demean(series: Sequence[float]) -> Tuple[List[float], float]:
    mean_value = sum(series) / len(series)
    return [value - mean_value for value in series], mean_value


def annualized_covariance_matrix(returns: Dict[str, List[float]]) -> List[List[float]]:
    matrix: List[List[float]] = []
    demeaned: Dict[str, List[float]] = {}
    for asset in ASSETS:
        demeaned[asset], _ = demean(returns[asset])
    count = len(next(iter(returns.values())))
    for asset_a in ASSETS:
        row = []
        for asset_b in ASSETS:
            total = 0.0
            for i in range(count):
                total += demeaned[asset_a][i] * demeaned[asset_b][i]
            row.append(total / (count - 1) * TRADING_DAYS)
        matrix.append(row)
    return matrix


def invert_matrix(matrix: List[List[float]]) -> List[List[float]]:
    size = len(matrix)
    augmented = [row[:] + [float(i == j) for j in range(size)] for i, row in enumerate(matrix)]

    for col in range(size):
        pivot_row = max(range(col, size), key=lambda r: abs(augmented[r][col]))
        if abs(augmented[pivot_row][col]) < 1e-12:
            raise ValueError("Matrix is singular and cannot be inverted.")
        if pivot_row != col:
            augmented[col], augmented[pivot_row] = augmented[pivot_row], augmented[col]

        pivot = augmented[col][col]
        factor = 1.0 / pivot
        augmented[col] = [value * factor for value in augmented[col]]

        for r in range(size):
            if r == col:
                continue
            factor = augmented[r][col]
            augmented[r] = [augmented[r][c] - factor * augmented[col][c] for c in range(2 * size)]

    inverse = [row[size:] for row in augmented]
    return inverse


def matrix_vector_product(matrix: List[List[float]], vector: Sequence[float]) -> List[float]:
    return [sum(matrix[i][j] * vector[j] for j in range(len(vector))) for i in range(len(matrix))]


def vector_dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def efficient_frontier(cov_matrix: List[List[float]], mu: Sequence[float]):
    inv_cov = invert_matrix(cov_matrix)
    ones = [1.0] * len(mu)

    A = vector_dot(ones, matrix_vector_product(inv_cov, ones))
    B = vector_dot(ones, matrix_vector_product(inv_cov, mu))
    C = vector_dot(mu, matrix_vector_product(inv_cov, mu))
    D = A * C - B ** 2

    min_return = min(mu)
    max_return = max(mu)
    targets = [min_return + (max_return - min_return) * i / 100 for i in range(101)]

    frontier = []
    for target in targets:
        lambda1 = (C - B * target) / D
        lambda2 = (A * target - B) / D
        weights = []
        for row in inv_cov:
            weights.append(
                lambda1 * sum(row[j] for j in range(len(mu))) +
                lambda2 * sum(row[j] * mu[j] for j in range(len(mu)))
            )
        portfolio_return = vector_dot(weights, mu)
        portfolio_variance = vector_dot(weights, matrix_vector_product(cov_matrix, weights))
        frontier.append((math.sqrt(portfolio_variance), portfolio_return, weights))

    gmvp_return = B / A
    gmvp_lambda1 = C / D
    gmvp_lambda2 = -B / D
    gmvp_weights = []
    for row in inv_cov:
        gmvp_weights.append(
            gmvp_lambda1 * sum(row[j] for j in range(len(mu))) +
            gmvp_lambda2 * sum(row[j] * mu[j] for j in range(len(mu)))
        )
    gmvp_vol = math.sqrt(vector_dot(gmvp_weights, matrix_vector_product(cov_matrix, gmvp_weights)))

    tangency_raw = matrix_vector_product(inv_cov, mu)
    tangency_scale = 1.0 / sum(tangency_raw)
    tangency_weights = [w * tangency_scale for w in tangency_raw]
    tangency_return = vector_dot(tangency_weights, mu)
    tangency_vol = math.sqrt(vector_dot(tangency_weights, matrix_vector_product(cov_matrix, tangency_weights)))

    return frontier, (gmvp_vol, gmvp_return, gmvp_weights), (tangency_vol, tangency_return, tangency_weights)


def random_portfolios(mu: Sequence[float], cov_matrix: List[List[float]], samples: int = 400):
    draws = []
    for _ in range(samples):
        weights = [random.random() for _ in mu]
        total = sum(weights)
        weights = [w / total for w in weights]
        ret = vector_dot(weights, mu)
        variance = vector_dot(weights, matrix_vector_product(cov_matrix, weights))
        draws.append((math.sqrt(variance), ret, weights))
    return draws


def to_percentage(value: float) -> float:
    return value * 100.0


def create_svg(frontier, gmvp, tangency, samples, asset_points, output_path: Path) -> None:
    width, height = 900, 600
    margin = 80

    all_vols = [point[0] for point in frontier] + [sample[0] for sample in samples] + [gmvp[0], tangency[0]] + [pt[0] for pt in asset_points]
    all_rets = [point[1] for point in frontier] + [sample[1] for sample in samples] + [gmvp[1], tangency[1]] + [pt[1] for pt in asset_points]

    min_vol, max_vol = min(all_vols), max(all_vols)
    min_ret, max_ret = min(all_rets), max(all_rets)

    padding_vol = 0.02 * (max_vol - min_vol)
    padding_ret = 0.02 * (max_ret - min_ret)
    if padding_vol == 0:
        padding_vol = 0.01
    if padding_ret == 0:
        padding_ret = 0.01

    min_vol -= padding_vol
    max_vol += padding_vol
    min_ret -= padding_ret
    max_ret += padding_ret

    def scale_x(vol: float) -> float:
        return margin + (vol - min_vol) / (max_vol - min_vol) * (width - 2 * margin)

    def scale_y(ret: float) -> float:
        return height - margin - (ret - min_ret) / (max_ret - min_ret) * (height - 2 * margin)

    svg_parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' viewBox='0 0 {width} {height}'>",
        "<style> .axis { stroke: #333; stroke-width: 2; } .tick { stroke: #888; stroke-width: 1; }",
        " .sample { fill: rgba(70,130,180,0.45); } .frontier { fill: none; stroke: #d62d20; stroke-width: 3; }",
        " .gmvp { fill: #ffa700; stroke: #333; stroke-width: 1.5; } .tangency { fill: #0057e7; stroke: #333; stroke-width: 1.5; }",
        " .asset { fill: #008744; stroke: #333; stroke-width: 1.2; } text { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 16px; } </style>"
    ]

    svg_parts.append(f"<rect x='0' y='0' width='{width}' height='{height}' fill='#fafafa' stroke='none' />")
    svg_parts.append(f"<line class='axis' x1='{margin}' y1='{height - margin}' x2='{width - margin}' y2='{height - margin}' />")
    svg_parts.append(f"<line class='axis' x1='{margin}' y1='{height - margin}' x2='{margin}' y2='{margin}' />")

    svg_parts.append(f"<text x='{width/2}' y='{height - margin/2}' text-anchor='middle'>Annualized volatility (%)</text>")
    svg_parts.append(f"<text x='{margin/2}' y='{height/2}' transform='rotate(-90 {margin/2},{height/2})' text-anchor='middle'>Annualized return (%)</text>")

    for i in range(6):
        vol_value = min_vol + (max_vol - min_vol) * i / 5
        x = scale_x(vol_value)
        svg_parts.append(f"<line class='tick' x1='{x}' y1='{height - margin}' x2='{x}' y2='{height - margin + 10}' />")
        svg_parts.append(f"<text x='{x}' y='{height - margin + 28}' text-anchor='middle'>{to_percentage(vol_value):.1f}</text>")

        ret_value = min_ret + (max_ret - min_ret) * i / 5
        y = scale_y(ret_value)
        svg_parts.append(f"<line class='tick' x1='{margin}' y1='{y}' x2='{margin - 10}' y2='{y}' />")
        svg_parts.append(f"<text x='{margin - 14}' y='{y + 5}' text-anchor='end'>{to_percentage(ret_value):.1f}</text>")

    for vol, ret, _ in samples:
        svg_parts.append(f"<circle class='sample' cx='{scale_x(vol)}' cy='{scale_y(ret)}' r='4' />")

    path_points = ' '.join(f"{scale_x(vol)},{scale_y(ret)}" for vol, ret, _ in frontier)
    svg_parts.append(f"<polyline class='frontier' points='{path_points}' />")

    svg_parts.append(f"<circle class='gmvp' cx='{scale_x(gmvp[0])}' cy='{scale_y(gmvp[1])}' r='7' />")
    svg_parts.append(f"<text x='{scale_x(gmvp[0]) + 12}' y='{scale_y(gmvp[1]) - 12}'>GMVP</text>")

    svg_parts.append(f"<rect class='tangency' x='{scale_x(tangency[0]) - 7}' y='{scale_y(tangency[1]) - 7}' width='14' height='14' rx='2' />")
    svg_parts.append(f"<text x='{scale_x(tangency[0]) + 12}' y='{scale_y(tangency[1]) - 12}'>Tangency</text>")

    for vol, ret, label in asset_points:
        svg_parts.append(f"<circle class='asset' cx='{scale_x(vol)}' cy='{scale_y(ret)}' r='6' />")
        svg_parts.append(f"<text x='{scale_x(vol) + 10}' y='{scale_y(ret) - 10}'>{label}</text>")

    svg_parts.append("</svg>")
    output_path.write_text('\n'.join(svg_parts), encoding='utf-8')


def summarize_weights(weights: Sequence[float]) -> List[float]:
    total = sum(weights)
    return [w / total for w in weights]


def main():
    csv_path = Path('temp.csv')
    _, price_data = read_close_prices(csv_path)
    returns = compute_log_returns(price_data)
    mu = annualize_mean(returns)
    cov_matrix = annualized_covariance_matrix(returns)

    frontier, gmvp, tangency = efficient_frontier(cov_matrix, mu)
    samples = random_portfolios(mu, cov_matrix, samples=400)

    asset_points = []
    for idx, asset in enumerate(ASSETS):
        variance = cov_matrix[idx][idx]
        asset_points.append((math.sqrt(variance), mu[idx], asset))

    output_path = Path('assets/efficient_frontier.svg')
    output_path.parent.mkdir(exist_ok=True)
    create_svg(frontier, gmvp, tangency, samples, asset_points, output_path)

    def fmt(values):
        return [round(v, 6) for v in values]

    print('Annualized mean returns:', fmt(mu))
    print('Annualized covariance matrix:')
    for row in cov_matrix:
        print(' ', fmt(row))

    print('Global minimum variance portfolio (vol, return):', round(gmvp[0], 6), round(gmvp[1], 6))
    print('Global minimum variance weights:', fmt(summarize_weights(gmvp[2])))
    print('Tangency portfolio (vol, return):', round(tangency[0], 6), round(tangency[1], 6))
    print('Tangency portfolio weights:', fmt(summarize_weights(tangency[2])))
    print('SVG saved to', output_path)


if __name__ == '__main__':
    main()

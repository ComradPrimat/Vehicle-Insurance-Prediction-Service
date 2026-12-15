"""Streaming training-pool EDA for Kaggle Playground S4E7. Run from repo root."""
import argparse
import json
from collections import Counter
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = {
    "Previously_Insured": "Уже есть страховка",
    "Vehicle_Damage": "Повреждения автомобиля",
    "Vehicle_Age": "Возраст автомобиля",
    "Age": "Возраст клиента",
    "Annual_Premium": "Годовая премия",
    "Vintage": "Дней с компанией",
    "Gender": "Пол",
    "Driving_License": "Права",
    "Region_Code": "Регион",
    "Policy_Sales_Channel": "Канал продаж",
    "Response": "Отклик",
}
MAP = {
    "Gender": {"Female": 0, "Male": 1},
    "Vehicle_Damage": {"No": 0, "Yes": 1},
    "Vehicle_Age": {"< 1 Year": 0, "1-2 Year": 1, "> 2 Years": 2},
}
BINS = {
    "Age": [20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80],
    "Annual_Premium": [2630, 2631, 10000, 20000, 30000, 40000, 50000, 60000, 80000, 100000],
    "Vintage": [30, 60, 90, 120, 150, 180, 210, 240, 270],
}
NOMINAL = ("Region_Code", "Policy_Sales_Channel")
CORR = [name for name in LABELS if name not in NOMINAL]


def collect(path, holdout, chunk_size=250_000):
    # Count parsed rows, even if the file contains blank lines.
    total = sum(len(c) for c in pd.read_csv(path, usecols=["id"], chunksize=chunk_size))
    pool = total - holdout
    if holdout < 0 or pool < 2:
        raise ValueError("Check holdout size")
    missing, counts, rates = Counter(), {}, {}
    for name in LABELS:
        counts[name], rates[name] = Counter(), Counter()
    sums = np.zeros(len(CORR))
    cross = np.zeros((len(CORR), len(CORR)))
    complete = adjusted = 0
    for chunk in pd.read_csv(path, nrows=pool, chunksize=chunk_size):
        missing.update(chunk.isna().sum().to_dict())
        if not chunk.Response.isin([0, 1]).all():
            raise ValueError("Response must be present and binary")
        mask = chunk.Region_Code.eq(39.2)
        adjusted += int(mask.sum())
        chunk.loc[mask, "Region_Code"] = 39
        for name, mapping in MAP.items():
            unknown = chunk[name].notna() & ~chunk[name].isin(mapping)
            if unknown.any():
                raise ValueError(f"Unknown category in {name}")
            chunk[name] = chunk[name].map(mapping)
        matrix = chunk[CORR].dropna().to_numpy(dtype=float)
        complete += len(matrix)
        sums += matrix.sum(axis=0)
        cross += matrix.T @ matrix
        for name in LABELS:
            if name == "Response":
                counts[name].update(chunk.Response.value_counts().to_dict())
                continue
            groups = chunk[name]
            if name in BINS:
                edges = [-np.inf, *BINS[name], np.inf]
                groups = pd.cut(groups, edges, labels=False, right=False)
            summary = chunk.Response.groupby(groups).agg(["size", "sum"])
            counts[name].update(summary["size"].to_dict())
            rates[name].update(summary["sum"].to_dict())

    if complete < 2:
        raise ValueError("Insufficient complete rows for correlation")
    centered = cross - np.outer(sums, sums) / complete
    scale = np.sqrt(np.maximum(0, np.diag(centered)))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = centered / np.outer(scale, scale)
    matrix = pd.DataFrame(corr, index=CORR, columns=CORR)
    distributions = {}
    for name, counter in counts.items():
        assert sum(counter.values()) + missing[name] == pool
        distributions[name] = [
            dict(group=label(name, key), rows=int(n),
                 positives=int(rates[name][key]) if name != "Response" else None)
            for key, n in sorted(counter.items())
        ]
    return dict(rows=pool, holdout=holdout, complete=complete, missing=dict(missing),
                corrected=adjusted, positives=int(counts["Response"][1]),
                corr=json.loads(matrix.to_json(orient="index")), distributions=distributions)


def fmt(n):
    return f"{n:,}".replace(",", " ")


def label(name, key):
    if name in BINS:
        bins = BINS[name]
        i = int(key)
        if i == 0:
            return "< " + fmt(bins[0])
        if i == len(bins):
            return "≥ " + fmt(bins[-1])
        lo, hi = bins[i-1], bins[i]-1
        return fmt(lo) if lo == hi else f"{fmt(lo)}–{fmt(hi)}"
    names = {
        "Previously_Insured": ["Нет", "Да"],
        "Vehicle_Damage": ["Нет", "Да"],
        "Vehicle_Age": ["< 1 года", "1–2 года", "> 2 лет"],
        "Gender": ["Женский", "Мужской"],
        "Driving_License": ["Нет", "Есть"],
        "Response": ["Нет", "Да"],
    }
    return names[name][int(key)] if name in names else f"{key:g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--holdout-rows", type=int, default=1_000_000)
    parser.add_argument("--output", type=Path, default=Path("docs/eda"))
    args = parser.parse_args()
    data = collect(args.train, args.holdout_rows)
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "summary.json").write_text(json.dumps(data, ensure_ascii=False, indent=2))
    (args.output / "index.html").write_text(report(data), encoding="utf-8")
    print(data["rows"], data["positives"], data["missing"], data["corrected"], data["corr"]["Response"])


def percent(ratio):
    return f"{ratio:.2%}".replace(".", ",")


def distribution(name, entries, total):
    entries = sorted(entries, key=lambda r: -r["rows"]) if name in NOMINAL else entries
    title = f'<h3>{LABELS[name]}</h3><small>{name}</small>'
    header = '<div class="row head"><span>Группа</span><span>Клиентов</span><span>Доля</span><span>Отклик</span></div>'
    rows = []
    for entry in entries:
        n = entry["rows"]
        rate = entry["positives"] / n
        share = n / total
        rows.append(f"""<div class="row"><span>{escape(entry['group'])}</span>
            <span>{fmt(n)}</span><span>{percent(share)}</span><b>{percent(rate)}</b>
            <i style="width:{share:.5%}"></i></div>""")
    more = ""
    if len(rows) > 10:
        more = f'<details><summary>Ещё {len(rows)-10} групп</summary>{header}{"".join(rows[10:])}</details>'
    return f'<article>{title}{header}{"".join(rows[:10])}{more}</article>'


def heatmap(corr):
    head = "".join(f'<th>{i+1}</th>' for i in range(len(CORR)))
    lines = [f'<thead><tr><th>Признак</th>{head}</tr></thead>']
    for i, name in enumerate(CORR):
        row = [f'<th>{i+1}. {LABELS[name]}</th>']
        for col in CORR:
            x = corr[name][col]
            if x is None:
                row.append("<td>—</td>")
                continue
            rgb = "230,128,73" if x < 0 else "32,171,142"
            row.append(f'<td title="{name} × {col}" style="background:rgba({rgb},{abs(x):.3f})">{x:+.2f}</td>')
        lines.append("<tr>" + "".join(row) + "</tr>")
    return '<div class="scroll"><table>' + "".join(lines) + "</table></div>"


CSS = """
*{box-sizing:border-box} body{background:#f6f5ef;color:#122f2e;font:16px/1.55 system-ui;margin:0}
main{max-width:1140px;padding:32px 4vw 70px;margin:auto}
h1,h2,h3{font-weight:600;letter-spacing:-.04em;line-height:1.13}
h1{font-size:clamp(37px,6vw,68px);max-width:760px;margin:32px 0 20px}
h2{font-size:clamp(27px,4vw,40px);margin:58px 0 18px}
h3{margin:0;font-size:24px} p,li{max-width:80ch} li{margin-bottom:10px}
small,nav,summary,.head{color:#42665e} small,nav{font:13px/2 monospace}
nav{border-bottom:1px solid #91aaa3;padding:6px 0} nav a{color:inherit;margin-right:12px}
strong{display:block;font-size:clamp(24px,3.4vw,42px);letter-spacing:-.035em;font-weight:550}
.grid,.stats{display:grid;gap:16px;align-items:start}
.grid{grid-template-columns:repeat(auto-fit,minmax(min(410px,100%),1fr))}
.stats{grid-template-columns:repeat(auto-fit,minmax(min(200px,100%),1fr));margin:34px 0 20px}
.track{height:24px;background:#d4ded9;overflow:hidden}
.track span{display:block;height:100%;background:#117e69}
article{background:#fffef9;padding:22px;border-top:2px solid #126955;break-inside:avoid}
.row{display:grid;grid-template-columns:1.35fr 1fr .9fr .9fr;position:relative;
text-align:right;font:14px/1.5 system-ui;font-variant-numeric:tabular-nums;
border-bottom:1px solid #dbe4df;padding:10px 0}
.row span:first-child,th:first-child{text-align:left} .row i{position:absolute;bottom:0;height:3px;background:#15836a}
.row b{color:#10745f;font-weight:600}.head{font-size:12px;margin-top:8px}
summary{cursor:pointer;padding:10px 0}summary:hover{color:#1d302b}
.scroll{overflow:auto}table{border-spacing:2px;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:9px;text-align:center;white-space:nowrap}th{font-weight:550}
th:first-child{position:sticky;left:0;background:#f6f5ef}code{overflow-wrap:anywhere}
@media(max-width:500px){article{padding:12px}.row{font-size:12px}.head{font-size:11px}.stats{grid-template-columns:1fr 1fr;font-size:14px}th,td{font-size:12px;padding:6px}}
"""


def report(data):
    total, pos = data["rows"], data["positives"]
    missing = sum(data["missing"].values())
    details = "".join(f"<tr><th>{escape(k)}</th><td>{fmt(n)}</td><td>{percent(n/total)}</td></tr>"
                      for k, n in data["missing"].items())
    cards = "".join(distribution(name, entries, total)
                    for name, entries in data["distributions"].items() if name != "Response")
    insights = []
    for name in ["Previously_Insured", "Vehicle_Damage", "Age"]:
        groups = data["distributions"][name]
        if len(groups) < 2:
            continue
        low, high = sorted(groups, key=lambda r: r["positives"]/r["rows"])[::len(groups)-1]
        insights.append(f"""<li><b>{LABELS[name]}.</b> В группе «{escape(high['group'])}» откликнулись
        {percent(high['positives']/high['rows'])} клиентов, в группе «{escape(low['group'])}» —
        {percent(low['positives']/low['rows'])}.</li>""")
    for entry in data["distributions"]["Annual_Premium"]:
        if entry["group"] == fmt(2630):
            insights.append(f"""<li><b>Премия.</b> Значение 2 630 встречается у {percent(entry['rows']/total)}
            клиентов. Стоит отдельно проверить, улучшит ли прогноз индикатор этой суммы.</li>""")
    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Отклик на предложение автострахования · EDA</title>
<style>{CSS}</style></head><body><main>
<nav>KAGGLE / S4E7 &nbsp; <a href="#dist">Распределения</a><a href="#corr">Корреляции</a><a href="#checks">Качество данных</a></nav>
<h1>Кто откликается на предложение автострахования?</h1>
<p>Весь обучающий пул до случайного отбора. Последние {fmt(data['holdout'])} строк зарезервированы для итоговой проверки и исключены из анализа.</p>
<div class="stats"><div>Строк<strong>{fmt(total)}</strong></div><div>Откликнулись<strong>{fmt(pos)}</strong></div>
<div>Доля откликов<strong>{percent(pos/total)}</strong></div><div>Пропусков<strong>{fmt(missing)}</strong></div></div>
<div class="track"><span style="width:{pos/total:.5%}"></span></div>
<p>Зелёным показана доля откликнувшихся. Остальные {fmt(total-pos)} клиентов не откликнулись.
Если всегда отвечать «нет», точность составит {percent(1-pos/total)}. Для оценки вероятностей полезнее сравнивать Log Loss и Brier score.</p>
<h2>Где различия заметнее</h2><ul>{''.join(insights)}</ul>
<p>Это наблюдаемые связи в данных Kaggle. Они не позволяют установить причину поведения конкретного человека.</p>
<h2 id="dist">Распределения</h2>
<p>Полоса показывает долю группы во всём обучающем пуле. Последний столбец — процент откликнувшихся внутри группы. Регионы и каналы отсортированы по числу клиентов. Для малых групп оценка нестабильна.</p>
<div class="grid">{cards}</div>
<h2 id="corr">Корреляции Пирсона</h2>
<p>Зелёные ячейки обозначают положительную связь, оранжевые — отрицательную. Цвет становится насыщеннее с ростом абсолютного значения коэффициента. Номера столбцов соответствуют номерам строк.</p>
{heatmap(data['corr'])}
<p>В расчёте {fmt(data['complete'])} строк с заполненными полями матрицы.
Единица означает «да», для пола — «мужской». Возраст автомобиля закодирован по порядку от 0 до 2.
У кодов региона и канала нет естественного порядка, поэтому их сравниваем по группам выше.
Идентификатор клиента исключён. Слабая линейная связь допускает сложную зависимость от возраста и других признаков.</p>
<h2 id="checks">Качество данных</h2>
<p>Пропуски подсчитаны до обработки. В распределениях строки без значения исключаются только из соответствующей группы.
При пропусках или значениях вне 0 и 1 в целевом столбце анализ останавливается.
Для кода региона применено исправление 39,2 → 39. Изменено строк — {fmt(data['corrected'])}.</p>
<table><thead><tr><th>Столбец</th><th>Пропуски</th><th>Доля</th></tr></thead><tbody>{details}</tbody></table>
<p>Повторить анализ из корня проекта</p>
<code>python scripts/eda.py --train data/raw/train.csv --holdout-rows {data['holdout']}</code>
</main></body></html>"""


if __name__ == "__main__":
    main()

"""Queries over the telemetry database.

Almost everything here is SQL. That is the whole reason for choosing SQLite
over a JSON log - each of these questions is one query rather than a Python
script written, debugged, and rewritten for the next question.
"""

from pathlib import Path

from src.telemetry import DB_PATH, connect

USD_TO_INR = 88.0


def _rows(conn, sql: str, params: tuple = ()) -> list:
    return conn.execute(sql, params).fetchall()


# ------------------------------------------------------------------ volume

def overview(conn) -> dict:
    r = _rows(conn, """
        SELECT COUNT(*)                                   AS runs,
               SUM(answered)                              AS answered,
               SUM(1 - answered)                          AS refused,
               SUM(retried)                               AS retried,
               ROUND(SUM(cost_usd), 6)                    AS total_cost,
               ROUND(AVG(cost_usd), 6)                    AS avg_cost,
               SUM(input_tokens)                          AS in_tokens,
               SUM(output_tokens)                         AS out_tokens
        FROM runs
    """)[0]
    return dict(r)


# ------------------------------------------------------------------ latency

def percentile(conn, column: str = "latency_ms", p: int = 95) -> float:
    """Compute a percentile by index.

    NTILE(100) OVER (ORDER BY col) is the textbook SQL approach, but it
    breaks below 100 rows: buckets 12 to 100 are empty at 11 rows, so
    'WHERE bucket = 95' matches nothing and returns 0. A metric that
    silently returns 0 when it cannot be computed is worse than one that
    refuses, because 0 looks like a real measurement.

    Sorting in Python is correct at any size and free at this scale. NTILE
    becomes the right choice when the dataset is too large to pull into
    memory.
    """
    values = [r["v"] for r in _rows(conn, f"""
        SELECT {column} AS v FROM runs
        WHERE {column} > 0 ORDER BY {column}
    """)]

    if not values:
        return 0.0

    index = min(int(len(values) * p / 100), len(values) - 1)
    return values[index]


def latency_summary(conn) -> dict:
    r = _rows(conn, """
        SELECT ROUND(MIN(latency_ms)) AS min,
               ROUND(AVG(latency_ms)) AS avg,
               ROUND(MAX(latency_ms)) AS max
        FROM runs WHERE latency_ms > 0
    """)[0]
    return {
        "min": r["min"] or 0, "avg": r["avg"] or 0, "max": r["max"] or 0,
        "p50": percentile(conn, p=50),
        "p95": percentile(conn, p=95),
    }


# --------------------------------------------------------------- breakdowns

def cost_by_path(conn) -> list:
    """Where questions stop, and what each path costs.

    The single most useful query. It is the cost structure, the guard
    effectiveness, and the retry rate in one result.
    """
    return _rows(conn, """
        SELECT stopped_at,
               COUNT(*)                 AS runs,
               ROUND(AVG(cost_usd), 6)  AS avg_cost,
               ROUND(SUM(cost_usd), 6)  AS total_cost,
               ROUND(AVG(latency_ms))   AS avg_ms
        FROM runs
        GROUP BY stopped_at
        ORDER BY total_cost DESC
    """)


def refusal_breakdown(conn) -> list:
    """Which refusal dominates. Different reasons need opposite fixes:
    not_in_documents means corpus gaps or chunking problems, out_of_scope
    means the router or the scope definition is wrong."""
    return _rows(conn, """
        SELECT refusal_reason,
               COUNT(*) AS n,
               ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM runs
                                         WHERE answered = 0), 1) AS pct
        FROM runs
        WHERE answered = 0
        GROUP BY refusal_reason
        ORDER BY n DESC
    """)


def guard_breakdown(conn) -> list:
    """Which input check fired. Separates injection from PII from length."""
    return _rows(conn, """
        SELECT guard_reason, COUNT(*) AS n
        FROM runs
        WHERE guard_allowed = 0
        GROUP BY guard_reason
        ORDER BY n DESC
    """)


def node_costs(conn) -> list:
    """How often each node runs and how slow it is."""
    return _rows(conn, """
        SELECT node,
               COUNT(*)                                AS executions,
               ROUND(AVG(latency_ms))                  AS avg_ms,
               ROUND(MAX(latency_ms))                  AS max_ms,
               COUNT(DISTINCT run_id)                  AS runs_touched
        FROM node_events
        GROUP BY node
        ORDER BY executions DESC
    """)


def retry_impact(conn) -> dict:
    """What retries cost. This is the p95 tail."""
    rows = _rows(conn, """
        SELECT retried,
               COUNT(*)                AS n,
               ROUND(AVG(cost_usd), 6) AS avg_cost,
               ROUND(AVG(latency_ms))  AS avg_ms
        FROM runs
        WHERE answered = 1
        GROUP BY retried
    """)
    out = {"no_retry": None, "retried": None}
    for r in rows:
        out["retried" if r["retried"] else "no_retry"] = dict(r)
    return out


def verifier_effect(conn) -> dict:
    """How often the verifier rejected something.

    KNOWN LIMITATION: unsupported_count records the FINAL verification only.
    A question that failed on attempt 1 and passed on retry shows 0 here,
    so this under-reports how often the verifier catches something. The
    retry count is the better proxy until a first_pass_unsupported column
    is added.
    """
    r = _rows(conn, """
        SELECT COUNT(*) AS verified_runs,
               SUM(CASE WHEN unsupported_count > 0 THEN 1 ELSE 0 END)
                                                     AS final_unsupported,
               SUM(retried)                          AS caught_then_retried
        FROM runs
        WHERE verified IS NOT NULL
    """)[0]
    return dict(r)


# ------------------------------------------------------------------ report

def report(path: Path = DB_PATH) -> None:
    with connect(path) as conn:
        o = overview(conn)

        if not o["runs"]:
            print("No runs recorded yet. Run: python -m src.telemetry")
            return

        print("=" * 72)
        print("GROUNDCHECK METRICS")
        print("=" * 72)

        print(f"\n  runs              : {o['runs']}")
        print(f"  answered          : {o['answered']} "
              f"({o['answered'] / o['runs']:.0%})")
        print(f"  refused           : {o['refused']} "
              f"({o['refused'] / o['runs']:.0%})")
        print(f"  retried           : {o['retried']} "
              f"({o['retried'] / o['runs']:.0%})")

        print(f"\n  total cost        : ${o['total_cost']:.6f} "
              f"(Rs {o['total_cost'] * USD_TO_INR:.4f})")
        print(f"  cost per question : ${o['avg_cost']:.6f} "
              f"(Rs {o['avg_cost'] * USD_TO_INR:.4f})")
        print(f"  projected 10k/mo  : Rs {o['avg_cost'] * 10000 * USD_TO_INR:.0f}")
        print(f"  tokens            : {o['in_tokens']} in / {o['out_tokens']} out")

        lat = latency_summary(conn)
        print(f"\n  latency p50       : {lat['p50']:.0f} ms")
        print(f"  latency p95       : {lat['p95']:.0f} ms")
        print(f"  latency max       : {lat['max']:.0f} ms")
        print(f"  latency avg       : {lat['avg']:.0f} ms  "
              f"(shown for contrast - percentiles are what matter)")

        print("\n--- cost by path ---")
        print(f"  {'stops at':<12} {'runs':>5} {'avg cost':>12} "
              f"{'total':>12} {'avg ms':>8}")
        for r in cost_by_path(conn):
            print(f"  {r['stopped_at'] or '?':<12} {r['runs']:>5} "
                  f"${r['avg_cost']:>11.6f} ${r['total_cost']:>11.6f} "
                  f"{r['avg_ms'] or 0:>8.0f}")

        print("\n--- refusals by reason ---")
        rows = refusal_breakdown(conn)
        if not rows:
            print("  none")
        for r in rows:
            print(f"  {r['refusal_reason'] or '?':<24} {r['n']:>3} "
                  f"({r['pct']:>5.1f}%)")

        guards = guard_breakdown(conn)
        if guards:
            print("\n--- blocked at the guard ---")
            for r in guards:
                print(f"  {r['guard_reason'] or '?':<24} {r['n']:>3}")

        print("\n--- nodes ---")
        print(f"  {'node':<12} {'runs':>5} {'avg ms':>8} {'max ms':>8}")
        for r in node_costs(conn):
            avg = r["avg_ms"] or 0
            mx = r["max_ms"] or 0
            print(f"  {r['node']:<12} {r['executions']:>5} {avg:>8.0f} {mx:>8.0f}")

        print("\n--- retry impact (answered questions only) ---")
        ri = retry_impact(conn)
        for label, key in [("no retry", "no_retry"), ("retried", "retried")]:
            d = ri[key]
            if d:
                print(f"  {label:<10} {d['n']:>3} runs  "
                      f"${d['avg_cost']:.6f}  {d['avg_ms']:.0f} ms")
        if ri["no_retry"] and ri["retried"]:
            cost_x = ri["retried"]["avg_cost"] / max(ri["no_retry"]["avg_cost"], 1e-9)
            ms_x = ri["retried"]["avg_ms"] / max(ri["no_retry"]["avg_ms"], 1)
            print(f"  a retry costs {cost_x:.1f}x more and takes {ms_x:.1f}x longer")

        ve = verifier_effect(conn)
        if ve["verified_runs"]:
            print("\n--- verifier ---")
            print(f"  reached the verifier      : {ve['verified_runs']}")
            print(f"  unsupported at final pass : {ve['final_unsupported'] or 0}")
            print(f"  caught then retried       : {ve['caught_then_retried'] or 0}")
            print("  NOTE: unsupported_count holds the FINAL verification only,")
            print("        so a claim caught on attempt 1 and fixed on retry")
            print("        shows as 0. This under-reports verifier catches.")

        if o["runs"] < 30:
            print(f"\n  NOTE: {o['runs']} runs is a small sample. Treat "
                  f"percentiles as indicative.")


if __name__ == "__main__":
    report()
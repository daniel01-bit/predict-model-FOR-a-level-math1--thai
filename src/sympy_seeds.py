"""SymPy-First deterministic parameter generators covering ALL 16 Syllabus 2560 chapters.

Guarantees mathematically consistent, solvable parameters and realistic difficulty calibration
BEFORE the LLM writes the Thai word problem.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import Callable

import sympy as sp


@dataclass(frozen=True)
class MathSeed:
    chapter_id: str
    params_description_th: str
    exact_answer: str
    sympy_code: str
    suggested_stars: int = 3
    archetype_id: str = ""
    # Optional: words the stem must contain so it asks for the seed's quantity ("a|b" = either word).
    ask_keywords: tuple[str, ...] = ()


def _pick(rng: random.Random, exclude: set[str] | None, options: tuple[str, ...]) -> str:
    """Choose one archetype id from ``options``, skipping excluded ones (all excluded = any)."""
    excl = exclude or set()
    return rng.choice([a for a in options if a not in excl] or list(options))


def _seed_sets(rng: random.Random, exclude: set[str] | None = None) -> MathSeed:
    only_a = rng.randint(5, 18)
    only_b = rng.randint(5, 18)
    only_c = rng.randint(5, 18)
    ab_only = rng.randint(2, 8)
    ac_only = rng.randint(2, 8)
    bc_only = rng.randint(2, 8)
    abc = rng.randint(2, 7)
    outside = rng.randint(3, 12)

    n_a = only_a + ab_only + ac_only + abc
    n_b = only_b + ab_only + bc_only + abc
    n_c = only_c + ac_only + bc_only + abc
    n_ab = ab_only + abc
    n_ac = ac_only + abc
    n_bc = bc_only + abc
    n_u = only_a + only_b + only_c + ab_only + ac_only + bc_only + abc + outside
    ans = outside

    code = (
        f"n_u, n_a, n_b, n_c = {n_u}, {n_a}, {n_b}, {n_c}\n"
        f"n_ab, n_ac, n_bc, n_abc = {n_ab}, {n_ac}, {n_bc}, {abc}\n"
        f"n_union = n_a + n_b + n_c - n_ab - n_ac - n_bc + n_abc\n"
        f"ANSWER = sp.Integer(n_u - n_union)\n"
        f"assert ANSWER >= 0 and n_union <= n_u"
    )
    desc = (
        f"กลุ่มตัวอย่างทั้งหมด {n_u} คน: ชอบ A {n_a} คน, ชอบ B {n_b} คน, ชอบ C {n_c} คน, "
        f"ชอบ A และ B {n_ab} คน, ชอบ A และ C {n_ac} คน, ชอบ B และ C {n_bc} คน, ชอบทั้ง 3 อย่าง {abc} คน "
        f"(ห้ามบอกข้อมูลซ้ำซ้อนเกินจำเป็น) -> ถามจำนวนคนที่ไม่ชอบทั้ง 3 อย่างเลย (คำตอบแน่นอน = {ans})"
    )
    return MathSeed("sets", desc, str(ans), code, suggested_stars=3, archetype_id="sets_three_venn_none")


def _seed_logic(rng: random.Random, exclude: set[str] | None = None) -> MathSeed:
    excl = exclude or set()
    opts = [a for a in ("logic_truth_count", "logic_false_implication") if a not in excl] or [
        "logic_truth_count",
        "logic_false_implication",
    ]
    pick = rng.choice(opts)
    labels = ("ก", "ข", "ค", "ง")
    if pick == "logic_truth_count":
        p_val = rng.choice([True, False])
        q_val = rng.choice([True, False])
        r_val = rng.choice([True, False])
        chosen = rng.sample(_LOGIC_PQR_BANK, 4)
        env = {"p": p_val, "q": q_val, "r": r_val}
        ans = sum(1 for py, _ in chosen if eval(py, {}, dict(env)))

        p_th = "จริง" if p_val else "เท็จ"
        q_th = "จริง" if q_val else "เท็จ"
        r_th = "จริง" if r_val else "เท็จ"
        stmts_py = "[" + ", ".join(py for py, _ in chosen) + "]"
        stmts_th = ", ".join(f"({lab}) ${tex}$" for lab, (_, tex) in zip(labels, chosen))
        code = (
            f"p, q, r = {p_val}, {q_val}, {r_val}\n"
            f"stmts = {stmts_py}\n"
            f"ANSWER = sp.Integer(sum(1 for s in stmts if s))\n"
            f"assert 0 <= ANSWER <= 4"
        )
        desc = (
            f"กำหนดให้ประพจน์ $p, q, r$ มีค่าความจริงเป็น {p_th}, {q_th}, {r_th} ตามลำดับ "
            f"พิจารณาข้อความต่อไปนี้: {stmts_th} "
            f"-> ถามว่ามีข้อความที่มีค่าความจริงเป็น “จริง” กี่ข้อ (ใช้ตัวเลือก 0, 1, 2, 3, 4 เท่านั้น; คำตอบแน่นอน = {ans})"
        )
        return MathSeed("logic", desc, str(ans), code, suggested_stars=3, archetype_id=pick)

    # Archetype 2: a compound implication X -> Y is FALSE, which forces X true and Y false and so fixes
    # every truth value; then count the true statements in a random set of 4.
    given_py, given_tex, (p_v, q_v, r_v, s_v) = rng.choice(_LOGIC_FALSE_IMPLICATIONS)
    chosen = rng.sample(_LOGIC_PQRS_BANK, 4)
    env = {"p": p_v, "q": q_v, "r": r_v, "s": s_v}
    ans = sum(1 for py, _ in chosen if eval(py, {}, dict(env)))
    stmts_py = "[" + ", ".join(py for py, _ in chosen) + "]"
    stmts_th = ", ".join(f"({lab}) ${tex}$" for lab, (_, tex) in zip(labels, chosen))
    code = (
        f"import itertools\n"
        f"fits = [v for v in itertools.product([True, False], repeat=4)\n"
        f"        if not (lambda p, q, r, s: {given_py})(*v)]\n"
        f"assert len(fits) == 1\n"
        f"p, q, r, s = fits[0]\n"
        f"stmts = {stmts_py}\n"
        f"ANSWER = sp.Integer(sum(1 for x in stmts if x))\n"
        f"assert 0 <= ANSWER <= 4"
    )
    desc = (
        f"กำหนดให้ประพจน์ ${given_tex}$ มีค่าความจริงเป็นเท็จ "
        f"พิจารณาข้อความต่อไปนี้: {stmts_th} "
        f"-> ถามว่ามีข้อความที่มีค่าความจริงเป็น “จริง” กี่ข้อ (ใช้ตัวเลือก 0, 1, 2, 3, 4 เท่านั้น; คำตอบแน่นอน = {ans}, 3-4 ดาว)"
    )
    return MathSeed("logic", desc, str(ans), code, suggested_stars=4, archetype_id=pick)


# Statement banks for the logic seeds: (Python expression, LaTeX).
_LOGIC_PQR_BANK: tuple[tuple[str, str], ...] = (
    ("(not p) or q", "p \\rightarrow q"),
    ("p and (not r)", "p \\land \\sim r"),
    ("q == r", "q \\leftrightarrow r"),
    ("(not (p or q)) or r", "(p \\lor q) \\rightarrow r"),
    ("(not q) or (not r)", "\\sim q \\lor \\sim r"),
    ("(p or r) and (not q)", "(p \\lor r) \\land \\sim q"),
    ("(not p) == r", "\\sim p \\leftrightarrow r"),
    ("(not r) or (p and q)", "r \\rightarrow (p \\land q)"),
    ("not (p and q)", "\\sim (p \\land q)"),
    ("(not (q or r)) or p", "\\sim (q \\lor r) \\lor p"),
    ("((not p) or q) and ((not q) or r)", "(p \\rightarrow q) \\land (q \\rightarrow r)"),
    ("(p == q) or r", "(p \\leftrightarrow q) \\lor r"),
)

_LOGIC_PQRS_BANK: tuple[tuple[str, str], ...] = (
    ("(not p) or r", "\\sim p \\lor r"),
    ("q == s", "q \\leftrightarrow s"),
    ("(p and (not q)) == (not r)", "(p \\land \\sim q) \\leftrightarrow \\sim r"),
    ("(r or q) or (not s)", "(r \\lor q) \\lor \\sim s"),
    ("p and s", "p \\land s"),
    ("(not q) or r", "\\sim q \\lor r"),
    ("q == r", "q \\leftrightarrow r"),
    ("(p or r) and (not s)", "(p \\lor r) \\land \\sim s"),
    ("(not p) == q", "\\sim p \\leftrightarrow q"),
    ("(not r) or s", "r \\rightarrow s"),
    ("p or (q and r)", "p \\lor (q \\land r)"),
    ("(not (q or s)) or p", "(q \\lor s) \\rightarrow p"),
)

# (X -> Y as a Python lambda body, LaTeX, the only (p, q, r, s) that makes it false)
_LOGIC_FALSE_IMPLICATIONS: tuple[tuple[str, str, tuple[bool, bool, bool, bool]], ...] = (
    ("(not (p and (not q))) or (r or s)", "(p \\land \\sim q) \\rightarrow (r \\lor s)", (True, False, False, False)),
    ("(not (p and q)) or (r or s)", "(p \\land q) \\rightarrow (r \\lor s)", (True, True, False, False)),
    ("(not ((not p) and q)) or (r or (not s))", "(\\sim p \\land q) \\rightarrow (r \\lor \\sim s)", (False, True, False, True)),
    ("(not (q and r)) or (p or s)", "(q \\land r) \\rightarrow (p \\lor s)", (False, True, True, False)),
    ("(not (p and s)) or ((not q) or r)", "(p \\land s) \\rightarrow (\\sim q \\lor r)", (True, True, False, True)),
)


def _seed_real_numbers(rng: random.Random, exclude: set[str] | None = None) -> MathSeed:
    excl = exclude or set()
    opts = [a for a in ("real_quad_ineq_int_sum", "real_poly_remainder_sum") if a not in excl] or [
        "real_quad_ineq_int_sum",
        "real_poly_remainder_sum",
    ]
    pick = rng.choice(opts)
    if pick == "real_quad_ineq_int_sum":
        r1 = rng.randint(-6, 3)
        r2 = r1 + rng.randint(3, 8)
        strict = rng.choice([True, False])
        ints = list(range(r1 + 1, r2)) if strict else list(range(r1, r2 + 1))
        ans = sum(ints)
        b_coef = -(r1 + r2)
        c_coef = r1 * r2
        op_py, op_tex = ("<", "<") if strict else ("<=", "\\leq")
        code = (
            f"ints = [k for k in range({r1 - 2}, {r2 + 3}) if (k - ({r1}))*(k - ({r2})) {op_py} 0]\n"
            f"assert len(ints) > 0\n"
            f"ANSWER = sp.Integer(sum(ints))"
        )
        desc = (
            f"จงหาผลบวกของจำนวนเต็ม x ทั้งหมดที่สอดคล้องอสมการ x^2 + ({b_coef})x + ({c_coef}) {op_tex} 0 "
            f"(คำตอบแน่นอน = {ans}, จำนวนเต็มคือ {ints})"
        )
        return MathSeed("real_numbers", desc, str(ans), code, suggested_stars=2, archetype_id=pick)

    # Archetype 2: Cubic polynomial Remainder Theorem — exact SymPy-verified p(x) = x^3 + a x^2 + b x + c
    a_v = rng.randint(-4, 4)
    b_v = rng.randint(-5, 5)
    c_v = rng.randint(-6, 6)
    p1 = 1 + a_v + b_v + c_v
    p_neg1 = -1 + a_v - b_v + c_v
    p2 = 8 + 4 * a_v + 2 * b_v + c_v
    ans = a_v + b_v + c_v  # Strictly p(1) - 1!
    code = (
        f"a, b, c = sp.symbols('a b c', real=True)\n"
        f"sol = sp.solve([sp.Eq(1 + a + b + c, {p1}), sp.Eq(-1 + a - b + c, {p_neg1}), sp.Eq(8 + 4*a + 2*b + c, {p2})], [a, b, c])\n"
        f"assert len(sol) == 3\n"
        f"ANSWER = sol[a] + sol[b] + sol[c]"
    )
    desc = (
        f"กำหนดพหุนาม P(x) = x^3 + ax^2 + bx + c โดยหารด้วย (x - 1), (x + 1) และ (x - 2) "
        f"เหลือเศษ {p1}, {p_neg1} และ {p2} ตามลำดับ -> จงหาค่าของ a + b + c "
        f"(หมายเหตุสำคัญ: P(1) = 1 + a + b + c = {p1} ดังนั้น a + b + c = {ans}, ห้ามตอบ {p1}!)"
    )
    return MathSeed("real_numbers", desc, str(ans), code, suggested_stars=3, archetype_id=pick)


def _seed_functions(rng: random.Random, exclude: set[str] | None = None) -> MathSeed:
    # 2 distinct non-overlapping archetypes (piecewise continuity lives exclusively in calculus!):
    # (A) Closed-interval quadratic range [x1, x2] with interior vertex
    # (B) Composite & inverse linear/quadratic function evaluation (f o g)^(-1)
    excl = exclude or set()
    opts = [a for a in ("func_quad_closed_range", "func_composite_inverse") if a not in excl] or [
        "func_quad_closed_range",
        "func_composite_inverse",
    ]
    pick = rng.choice(opts)
    if pick == "func_quad_closed_range":
        a = rng.choice([1, 2, 3])
        h = rng.randint(2, 6)
        k = rng.randint(1, 8)
        x1 = h - rng.randint(2, 4)
        x2 = h + rng.randint(1, 3)
        b_lin = -2 * a * h
        c_const = a * (h**2) + k
        f_x1 = a * ((x1 - h) ** 2) + k
        f_x2 = a * ((x2 - h) ** 2) + k
        max_val = max(f_x1, f_x2)
        min_val = k
        ans = max_val - min_val
        code = (
            f"x = sp.Symbol('x', real=True)\n"
            f"f = {a}*x**2 + ({b_lin})*x + ({c_const})\n"
            f"rng_set = sp.calculus.util.function_range(f, x, sp.Interval({x1}, {x2}))\n"
            f"assert isinstance(rng_set, sp.Interval)\n"
            f"ANSWER = rng_set.sup - rng_set.inf\n"
            f"assert ANSWER > 0"
        )
        desc = (
            f"กำหนดฟังก์ชัน f(x) = {a}x^2 + ({b_lin})x + ({c_const}) บนช่วงปิด [{x1}, {x2}] "
            f"(จุดยอดอยู่ภายในช่วงปิด ต้องเช็กทั้งจุดยอดและจุดปลายช่วง) "
            f"-> จงหาผลต่างระหว่างค่าสูงสุดสัมบูรณ์และค่าต่ำสุดสัมบูรณ์ของ f บนช่วงนี้ (คำตอบแน่นอน = {ans}, 3-4 ดาว)"
        )
        return MathSeed("functions", desc, str(ans), code, suggested_stars=3, archetype_id=pick)

    # Archetype B: Composite & Inverse function (g^{-1} o f)(x0)
    m = rng.choice([2, 3, 4])
    b = rng.randint(1, 7)
    x_ans = rng.randint(3, 10)
    target_y = m * x_ans + b  # g(x_ans) = target_y -> g^{-1}(target_y) = x_ans
    x0 = rng.randint(2, 5)
    p_coef = rng.choice([1, 2])
    q_const = target_y - p_coef * (x0**2)
    ans = x_ans
    code = (
        f"x, y = sp.symbols('x y', real=True)\n"
        f"f_val = {p_coef}*({x0})**2 + ({q_const})\n"
        f"sols = sp.solve(sp.Eq({m}*x + {b}, f_val), x)\n"
        f"assert len(sols) == 1\n"
        f"ANSWER = sols[0]\n"
        f"assert ANSWER > 0"
    )
    desc = (
        f"กำหนดฟังก์ชัน f(x) = {p_coef}x^2 + ({q_const}) และ g(x) = {m}x + {b} "
        f"จงหาค่าของ (g^(-1) o f)({x0}) (คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("functions", desc, str(ans), code, suggested_stars=3, archetype_id=pick)


def _seed_expo_log(rng: random.Random, exclude: set[str] | None = None) -> MathSeed:
    excl = exclude or set()
    opts = [a for a in ("expo_log_domain_quad", "expo_sub_roots_sum") if a not in excl] or [
        "expo_log_domain_quad",
        "expo_sub_roots_sum",
    ]
    pick = rng.choice(opts)
    if pick == "expo_log_domain_quad":
        c = rng.choice([3, 4, 5])
        p_u = rng.randint(1, c - 1)
        u = 2**p_u
        v = 2 ** (c - p_u)
        x_true = max(u, v) + rng.randint(2, 6)
        a = x_true - u
        b = x_true - v
        code = (
            f"x = sp.Symbol('x', real=True)\n"
            f"sols = sp.solve(sp.Eq((x - {a})*(x - {b}), 2**{c}), x)\n"
            f"valid = [s for s in sols if s > max({a}, {b})]\n"
            f"assert len(valid) == 1\n"
            f"ANSWER = valid[0]"
        )
        desc = (
            f"จงหาค่าจำนวนจริง x ที่สอดคล้องสมการ log_2(x - {a}) + log_2(x - {b}) = {c} "
            f"(ต้องตรวจโดเมนหลัง log > 0; คำตอบแน่นอน = {x_true})"
        )
        return MathSeed("expo_log", desc, str(x_true), code, suggested_stars=3, archetype_id=pick)

    # Archetype 2: Exponential substitution 4^x - (u+v)*2^x + u*v = 0
    base = rng.choice([2, 2, 3])
    p1 = rng.randint(0, 3)
    p2 = p1 + rng.randint(1, 3 if base == 2 else 2)
    u, v = base**p1, base**p2
    ask = rng.choice(["sum", "sum", "diff", "sq_sum"])
    ans = {"sum": p1 + p2, "diff": p2 - p1, "sq_sum": p1**2 + p2**2}[ask]
    combine = {"sum": "sum(xs)", "diff": "max(xs) - min(xs)", "sq_sum": "sum(x**2 for x in xs)"}[ask]
    ask_th = {
        "sum": "ผลบวกของคำตอบจำนวนจริง x ทั้งหมด",
        "diff": "ผลต่างระหว่างคำตอบที่มากกว่ากับคำตอบที่น้อยกว่า",
        "sq_sum": "ผลบวกกำลังสองของคำตอบจำนวนจริง x ทั้งหมด",
    }[ask]
    code = (
        f"t = sp.Symbol('t', positive=True)\n"
        f"ts = sp.solve(sp.Eq(t**2 - {u + v}*t + {u * v}, 0), t)\n"
        f"xs = [sp.nsimplify(sp.log(val, {base})) for val in ts]\n"
        f"assert len(xs) == 2\n"
        f"ANSWER = sp.Integer({combine})"
    )
    desc = (
        f"จงหา{ask_th}ของสมการ {base * base}^x - {u + v}({base}^x) + {u * v} = 0 "
        f"(คำตอบแน่นอน = {ans}, 3-4 ดาว)"
    )
    return MathSeed("expo_log", desc, str(ans), code, suggested_stars=4, archetype_id=pick)


def _seed_trigonometry(rng: random.Random, exclude: set[str] | None = None) -> MathSeed:
    excl = exclude or set()
    opts = [a for a in ("trig_arctan_sum", "trig_double_angle", "trig_law_of_cosines") if a not in excl] or [
        "trig_arctan_sum",
        "trig_double_angle",
        "trig_law_of_cosines",
    ]
    pick = rng.choice(opts)
    if pick == "trig_arctan_sum":
        p = rng.randint(2, 8)
        q = rng.randint(p + 1, 9)
        op = rng.choice(["+", "-"])
        val = sp.Rational(p + q, p * q - 1) if op == "+" else sp.Rational(q - p, p * q + 1)
        ans_str = str(int(val)) if val.q == 1 else f"{val.p}/{val.q}"
        code = (
            f"p, q = sp.Integer({p}), sp.Integer({q})\n"
            f"assert p * q > 1\n"
            f"ANSWER = sp.simplify(sp.expand_trig(sp.tan(sp.atan(sp.Rational(1, p)) {op} sp.atan(sp.Rational(1, q)))))"
        )
        desc = (
            f"กำหนดให้มุม theta = arctan(1/{p}) {op} arctan(1/{q}) (เขียน \\theta และตัวเลขเศษส่วนให้ครบ ห้ามเว้นว่าง) "
            f"จงหาค่าของ tan(theta) (คำตอบแน่นอน = {ans_str})"
        )
        return MathSeed("trigonometry", desc, ans_str, code, suggested_stars=3, archetype_id=pick)

    if pick == "trig_double_angle":
        a, b, c = rng.choice([(3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25), (20, 21, 29), (9, 40, 41), (12, 35, 37)])
        if rng.random() < 0.5:
            a, b = b, a
        quad = rng.choice([1, 2])  # sin > 0 in both; cos < 0 in quadrant 2
        cos_sign = 1 if quad == 1 else -1
        given = rng.choice(["sin", "cos"])
        target = rng.choice(["sin", "cos"])
        if given == "sin":
            given_th = f"sin(theta) = {a}/{c}"
            setup = f"s = sp.Rational({a}, {c})\nco = {cos_sign} * sp.sqrt(1 - s**2)\n"
        else:
            given_th = f"cos(theta) = {cos_sign * b}/{c}"
            setup = f"co = sp.Rational({cos_sign * b}, {c})\ns = sp.sqrt(1 - co**2)\n"
        ans = 2 * a * b * cos_sign if target == "sin" else b * b - a * a
        expr = "2 * s * co" if target == "sin" else "co**2 - s**2"
        quad_th = "มุมแหลม theta อยู่ในจตุภาคที่ 1" if quad == 1 else "มุม theta อยู่ในจตุภาคที่ 2 (pi/2 < theta < pi)"
        code = (
            f"{setup}"
            f"ANSWER = sp.Integer({c**2}) * ({expr})\n"
            f"assert ANSWER.is_integer"
        )
        desc = (
            f"กำหนด{quad_th} โดย {given_th} "
            f"จงหาค่าของ {c**2} {target}(2*theta) (คำตอบแน่นอน = {ans}, 3 ดาว)"
        )
        return MathSeed("trigonometry", desc, str(ans), code, suggested_stars=3, archetype_id=pick)

    # Archetype 3: Law of Cosines with 60 or 120 degrees
    s1 = rng.randint(4, 9)
    s2 = rng.randint(5, 10)
    deg = rng.choice([60, 120])
    cos_val = sp.Rational(1, 2) if deg == 60 else sp.Rational(-1, 2)
    ans = int(s1**2 + s2**2 - 2 * s1 * s2 * cos_val)
    code = (
        f"a, b = sp.Integer({s1}), sp.Integer({s2})\n"
        f"c_sq = a**2 + b**2 - 2*a*b*sp.cos(sp.rad({deg}))\n"
        f"assert c_sq > 0\n"
        f"ANSWER = sp.simplify(c_sq)"
    )
    desc = (
        f"สามเหลี่ยม ABC มีด้าน a = {s1} หน่วย, ด้าน b = {s2} หน่วย และมุม C = {deg} องศา "
        f"จงหาค่ากำลังสองของความยาวด้าน c (c^2; คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("trigonometry", desc, str(ans), code, suggested_stars=3, archetype_id=pick)


def _seed_complex_numbers(rng: random.Random, exclude: set[str] | None = None) -> MathSeed:
    excl = exclude or set()
    opts = [a for a in ("complex_modulus_prod", "complex_conjugate_poly") if a not in excl] or [
        "complex_modulus_prod",
        "complex_conjugate_poly",
    ]
    pick = rng.choice(opts)
    if pick == "complex_modulus_prod":
        triples = [(3, 4, 5), (4, 3, 5), (6, 8, 10), (5, 12, 13), (12, 5, 13), (8, 15, 17), (15, 8, 17)]
        a1, b1, r1 = rng.choice(triples)
        a2, b2, r2 = rng.choice(triples[:5])
        s1 = rng.choice([1, -1])
        s2 = rng.choice([1, -1])
        n_pow = rng.choice([2, 3, 4]) if r1 <= 5 else rng.choice([2, 3])
        op = rng.choice(["*", "/"])
        z1_tex = f"{a1} {'+' if s1 > 0 else '-'} {b1}i"
        z2_tex = f"{a2} {'+' if s2 > 0 else '-'} {b2}i"
        val = sp.Integer(r1) ** n_pow * (sp.Integer(r2) if op == "*" else sp.Rational(1, r2))
        ans = _frac_str(val)
        op_tex = "\\cdot" if op == "*" else "/"
        code = (
            f"z1 = {a1} + ({s1 * b1})*sp.I\n"
            f"z2 = {a2} + ({s2 * b2})*sp.I\n"
            f"ANSWER = sp.simplify(sp.Abs(sp.expand(z1**{n_pow}) {op} sp.conjugate(z2)))\n"
            f"assert ANSWER > 0"
        )
        desc = (
            f"กำหนดจำนวนเชิงซ้อน $z_1 = {z1_tex}$ และ $z_2 = {z2_tex}$ "
            f"จงหาค่าของ $|z_1^{{{n_pow}}} {op_tex} \\overline{{z_2}}|$ "
            f"(ใช้สัญลักษณ์ $\\overline{{z_2}}$ เท่านั้น ห้ามใช้ conj หรือ bar; คำตอบแน่นอน = {ans}, 3 ดาว)"
        )
        return MathSeed("complex_numbers", desc, str(ans), code, suggested_stars=3, archetype_id=pick)

    # Archetype 2: Real-coefficient quadratic with complex root p + qi -> find b - a > 0
    p = rng.choice([-4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7])
    q = rng.randint(1, 6)
    a_coef = -2 * p
    b_coef = p**2 + q**2
    ask_py, ask_tex = rng.choice([("b - a", "b - a"), ("a + b", "a + b"), ("2*b + a", "2b + a"), ("b - 2*a", "b - 2a")])
    ans = int(sp.sympify(ask_py, locals={"a": sp.Integer(a_coef), "b": sp.Integer(b_coef)}))
    p_q_tex = f"{p} {'+' if q > 0 else '-'} {abs(q)}i"
    code = (
        f"x = sp.Symbol('x')\n"
        f"z = {p} + {q}*sp.I\n"
        f"poly = sp.expand((x - z) * (x - sp.conjugate(z)))\n"
        f"a = poly.coeff(x, 1)\n"
        f"b = poly.coeff(x, 0)\n"
        f"assert a.is_real and b.is_real\n"
        f"ANSWER = sp.Integer({ask_py})"
    )
    desc = (
        f"กำหนดให้จำนวนเชิงซ้อน $z = {p_q_tex}$ เป็นคำตอบหนึ่งของสมการพหุนาม $x^2 + ax + b = 0$ "
        f"เมื่อ $a, b$ เป็นจำนวนจริง จงหาค่าของ ${ask_tex}$ (ใช้ทฤษฎีรากสังยุค; คำตอบแน่นอน = {ans}, 3-4 ดาว)"
    )
    return MathSeed("complex_numbers", desc, str(ans), code, suggested_stars=4, archetype_id=pick)


def _seed_matrices(rng: random.Random, exclude: set[str] | None = None) -> MathSeed:
    excl = exclude or set()
    opts = [a for a in ("mat_det_power", "mat_2x2_linear_system") if a not in excl] or [
        "mat_det_power",
        "mat_2x2_linear_system",
    ]
    pick = rng.choice(opts)
    if pick == "mat_det_power":
        n = rng.choice([2, 3])
        det_b = rng.choice([-4, -3, -2, 2, 3, 4])
        k = rng.choice([2, 3]) if n == 3 else rng.choice([2, 3, 4])
        det_a = rng.choice([-5, -4, -3, -2, 2, 3, 4, 5])
        form = rng.choice(["kA2Binv", "kAtB", "adjA_B", "kAinvB2"])
        if form == "kA2Binv":
            val = sp.Rational(k**n * det_a**2, det_b)
            expr_th, expr_py = f"det({k} A^2 B^(-1))", "(k**n) * (det_a**2) / det_b"
        elif form == "kAtB":
            val = sp.Integer(k**n * det_a * det_b)
            expr_th, expr_py = f"det({k} A^t B)", "(k**n) * det_a * det_b"
        elif form == "adjA_B":
            val = sp.Integer(det_a ** (n - 1) * det_b)
            expr_th, expr_py = "det(adj(A) B)", "det_a**(n - 1) * det_b"
        else:
            val = sp.Rational(k**n * det_b**2, det_a)
            expr_th, expr_py = f"det({k} A^(-1) B^2)", "(k**n) * (det_b**2) / det_a"
        ans = _frac_str(val)
        code = (
            f"det_a, det_b, k, n = sp.Integer({det_a}), sp.Integer({det_b}), sp.Integer({k}), {n}\n"
            f"assert det_a != 0 and det_b != 0\n"
            f"ANSWER = sp.Rational({expr_py})"
        )
        desc = (
            f"กำหนดเมทริกซ์ A และ B ขนาด {n} x {n} โดย det(A) = {det_a} และ det(B) = {det_b} "
            f"-> จงหาค่าของ {expr_th} (คำตอบแน่นอน = {ans})"
        )
        return MathSeed("matrices", desc, ans, code, suggested_stars=3, archetype_id=pick)

    # Archetype 2: 2x2 Matrix linear system AX = B solving for x + y (det(A) != 0)
    a11, a12 = rng.randint(2, 5), rng.randint(1, 4)
    a21, a22 = rng.randint(1, 4), rng.randint(2, 5)
    while a11 * a22 - a12 * a21 == 0:
        a22 += 1
    x_true = rng.randint(2, 8)
    y_true = rng.randint(2, 8)
    b1 = a11 * x_true + a12 * y_true
    b2 = a21 * x_true + a22 * y_true
    ans = x_true + y_true
    code = (
        f"A = sp.Matrix([[{a11}, {a12}], [{a21}, {a22}]])\n"
        f"B = sp.Matrix([{b1}, {b2}])\n"
        f"assert A.det() != 0\n"
        f"X = A.inv() * B\n"
        f"ANSWER = X[0] + X[1]"
    )
    desc = (
        f"กำหนดสมการเมทริกซ์ [[{a11}, {a12}], [{a21}, {a22}]] * [[x], [y]] = [[{b1}], [{b2}]] "
        f"จงหาค่าของ x + y (คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("matrices", desc, str(ans), code, suggested_stars=3, archetype_id=pick)


def _seed_sequences_series(rng: random.Random, exclude: set[str] | None = None) -> MathSeed:
    # 3-4 Star Reverse-Construction across 2 archetypes:
    # (A) Mixed arithmetic + geometric equation a_n + b_n = K: pick integer n > 0 FIRST, compute K
    # (B) Convergent infinite geometric series with shifted start index (n=1 vs n=0)
    if _pick(rng, exclude, ("seq_arith_geo_mixed_n", "seq_infinite_geometric_sum")) == "seq_arith_geo_mixed_n":
        n_true = rng.randint(4, 7)
        a1 = rng.randint(2, 6)
        d = rng.randint(2, 5)
        b1 = rng.choice([1, 2, 3])
        r = 2
        a_n = a1 + (n_true - 1) * d
        b_n = b1 * (r ** (n_true - 1))
        K = a_n + b_n
        code = (
            f"n_sols = [n for n in range(1, 20) if ({a1} + (n - 1)*{d}) + ({b1} * {r}**(n - 1)) == {K}]\n"
            f"assert len(n_sols) == 1 and n_sols[0] > 0\n"
            f"ANSWER = sp.Integer(n_sols[0])"
        )
        desc = (
            f"กำหนดลำดับเลขคณิต a_n มี a_1 = {a1}, ผลต่างร่วม d = {d} "
            f"และลำดับเรขาคณิต b_n มี b_1 = {b1}, อัตราส่วนร่วม r = {r} "
            f"ถ้าพบว่า a_n + b_n = {K} จงหาจำนวนเต็มบวก n (คำตอบแน่นอน = {n_true}, 3-4 ดาว)"
        )
        return MathSeed("sequences_series", desc, str(n_true), code, suggested_stars=4, archetype_id="seq_arith_geo_mixed_n")

    num, den = rng.choice([(1, 2), (1, 3), (2, 3), (1, 4), (3, 4), (2, 5), (3, 5), (1, 5), (4, 5), (1, 6), (5, 6), (3, 7)])
    # Sum_{n=1}^{inf} c * (num/den)^n = c * (num/den) / (1 - num/den) = c * num / (den - num)
    c_mult = (den - num) * rng.randint(2, 6)
    val = sp.Rational(c_mult * num, den - num)
    ans = str(int(val))
    code = (
        f"c, r = sp.Integer({c_mult}), sp.Rational({num}, {den})\n"
        f"assert abs(r) < 1\n"
        f"ANSWER = (c * r) / (1 - r)\n"
        f"assert ANSWER > 0"
    )
    desc = (
        f"จงหาผลบวกของอนุกรมอนันต์ $\\sum_{{n=1}}^{{\\infty}} {c_mult}\\left(\\frac{{{num}}}{{{den}}}\\right)^n$ "
        f"(ระวังดัชนีเริ่มต้น $n=1$ ไม่ใช่ $n=0$; คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("sequences_series", desc, ans, code, suggested_stars=3, archetype_id="seq_infinite_geometric_sum")


def _seed_analytic_geometry(rng: random.Random, exclude: set[str] | None = None) -> MathSeed:
    # 3-4 Star Pythagorean-Triple Conics (Ellipse focal triangle perimeter OR Hyperbola focal length)
    if _pick(rng, exclude, ("conic_ellipse_focal_perimeter", "conic_hyperbola_focal_axis")) == "conic_ellipse_focal_perimeter":
        triples = [(5, 4, 3), (5, 3, 4), (13, 12, 5), (10, 8, 6), (17, 15, 8)]
        a, b, c = rng.choice(triples)
        h, k = rng.randint(-4, 4), rng.randint(-4, 4)
        # Perimeter of triangle F1-P-F2 for any point P on the ellipse is strictly 2a + 2c
        ans = 2 * a + 2 * c
        code = (
            f"a, b = sp.Integer({a}), sp.Integer({b})\n"
            f"assert a > b > 0\n"
            f"c = sp.sqrt(a**2 - b**2)\n"
            f"assert c.is_integer and c > 0\n"
            f"ANSWER = 2*a + 2*c"
        )
        desc = (
            f"วงรีมีสมการ (x - ({h}))^2 / {a**2} + (y - ({k}))^2 / {b**2} = 1 มีจุดโฟกัสคือ F_1 และ F_2 "
            f"ถ้า P เป็นจุดใดๆ บนวงรีนี้ที่ไม่ใช่จุดยอดบนแกนเอก จงหาความยาวรอบรูปของสามเหลี่ยม PF_1F_2 "
            f"(ใช้สมบัติ PF_1 + PF_2 = 2a และ F_1F_2 = 2c; คำตอบแน่นอน = {ans}, 3-4 ดาว)"
        )
        return MathSeed("analytic_geometry", desc, str(ans), code, suggested_stars=4, archetype_id="conic_ellipse_focal_perimeter")

    # Archetype B: Hyperbola with Pythagorean triple c^2 = a^2 + b^2
    h_triples = [(3, 4, 5), (4, 3, 5), (5, 12, 13), (6, 8, 10), (8, 15, 17)]
    a, b, c = rng.choice(h_triples)
    h, k = rng.randint(-3, 3), rng.randint(-3, 3)
    # Ask for 2c + 2a (sum of focal distance and transverse axis length, guaranteed positive integer)
    ans = 2 * c + 2 * a
    code = (
        f"a, b = sp.Integer({a}), sp.Integer({b})\n"
        f"c = sp.sqrt(a**2 + b**2)\n"
        f"assert a > 0 and b > 0 and c.is_integer\n"
        f"ANSWER = 2*c + 2*a"
    )
    desc = (
        f"ไฮเพอร์โบลามีสมการ (x - ({h}))^2 / {a**2} - (y - ({k}))^2 / {b**2} = 1 "
        f"(ห้ามกำหนดจุดบนไฮเพอร์โบลาที่อยู่บนเส้นกำกับเด็ดขาด) "
        f"จงหาผลบวกของระยะห่างระหว่างจุดโฟกัสทั้งสองกับความยาวแกนตามขวาง (คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("analytic_geometry", desc, str(ans), code, suggested_stars=3, archetype_id="conic_hyperbola_focal_axis")


def _seed_vectors_3d(rng: random.Random, exclude: set[str] | None = None) -> MathSeed:
    # 3-4 Star 3D Vectors: Parallelepiped Volume |u . (v x w)| > 0 OR Parallelogram Area^2 |u x v|^2 > 0
    if _pick(rng, exclude, ("vec_parallelepiped_volume", "vec_parallelogram_area_sq")) == "vec_parallelepiped_volume":
        for _ in range(30):
            u = [rng.randint(1, 4), rng.randint(-2, 3), rng.randint(0, 3)]
            v = [rng.randint(-2, 3), rng.randint(1, 4), rng.randint(-2, 2)]
            w = [rng.randint(0, 3), rng.randint(-2, 2), rng.randint(1, 4)]
            vol = abs(int(sp.Matrix([u, v, w]).det()))
            if 4 <= vol <= 80:
                code = (
                    f"u = sp.Matrix({u})\n"
                    f"v = sp.Matrix({v})\n"
                    f"w = sp.Matrix({w})\n"
                    f"vol = sp.Abs(u.dot(v.cross(w)))\n"
                    f"assert vol > 0\n"
                    f"ANSWER = vol"
                )
                desc = (
                    f"กำหนดเวกเตอร์ในสามมิติ u = ({u[0]}, {u[1]}, {u[2]}), v = ({v[0]}, {v[1]}, {v[2]}), "
                    f"และ w = ({w[0]}, {w[1]}, {w[2]}) (ห้ามเปลี่ยนเลขเวกเตอร์ในเฉลยเด็ดขาด) "
                    f"จงหาปริมาตรของทรงสี่เหลี่ยมด้านขนานที่มีเวกเตอร์ทั้งสามเป็นด้านประกอบ (คำตอบแน่นอน = {vol}, 4 ดาว)"
                )
                return MathSeed("vectors_3d", desc, str(vol), code, suggested_stars=4, archetype_id="vec_parallelepiped_volume")

    for _ in range(30):
        u = [rng.randint(1, 4), rng.randint(-2, 3), rng.randint(1, 3)]
        v = [rng.randint(-2, 3), rng.randint(1, 4), rng.randint(-2, 3)]
        cx = sp.Matrix(u).cross(sp.Matrix(v))
        area_sq = int(cx.dot(cx))
        if area_sq > 0:
            code = (
                f"u = sp.Matrix({u})\n"
                f"v = sp.Matrix({v})\n"
                f"cx = u.cross(v)\n"
                f"area_sq = cx.dot(cx)\n"
                f"assert area_sq > 0\n"
                f"ANSWER = area_sq"
            )
            desc = (
                f"กำหนดเวกเตอร์ในสามมิติ u = ({u[0]}, {u[1]}, {u[2]}) และ v = ({v[0]}, {v[1]}, {v[2]}) "
                f"จงหาค่ากำลังสองของพื้นที่รูปสี่เหลี่ยมด้านขนานที่มี u และ v เป็นด้านประชิด (|u x v|^2; คำตอบแน่นอน = {area_sq}, 3-4 ดาว)"
            )
            return MathSeed("vectors_3d", desc, str(area_sq), code, suggested_stars=3, archetype_id="vec_parallelogram_area_sq")

    raise RuntimeError("Failed to generate non-degenerate 3D vector seed")


def _seed_statistics(rng: random.Random, exclude: set[str] | None = None) -> MathSeed:
    excl = exclude or set()
    opts = [a for a in ("stat_sorted_mean", "stat_weighted_mean") if a not in excl] or [
        "stat_sorted_mean",
        "stat_weighted_mean",
    ]
    pick = rng.choice(opts)
    if pick == "stat_sorted_mean":
        a = rng.randint(4, 10)
        b = a + rng.randint(2, 5)
        x_true = b + rng.randint(2, 5)
        d = x_true + rng.randint(2, 5)
        base_e = d + rng.randint(2, 6)
        rem = (a + b + x_true + d + base_e) % 5
        e = base_e + ((5 - rem) % 5)
        mean_val = (a + b + x_true + d + e) // 5

        code = (
            f"x = sp.Symbol('x')\n"
            f"data = [{a}, {b}, x, {d}, {e}]\n"
            f"sol = sp.solve(sp.Eq(sum(data) / sp.Integer(5), {mean_val}), x)[0]\n"
            f"assert {b} <= sol <= {d}\n"
            f"ANSWER = sol"
        )
        desc = (
            f"ข้อมูล 5 จำนวนเรียงจากน้อยไปมากคือ {a}, {b}, x, {d}, {e} "
            f"ถ้าค่าเฉลี่ยเลขคณิตเท่ากับ {mean_val} จงหาค่าของ x (ห้ามกำหนดมัธยฐานขัดแย้งกับค่าเฉลี่ย; "
            f"คำตอบแน่นอน = {x_true}, คงลำดับ {b} <= {x_true} <= {d})"
        )
        return MathSeed("statistics", desc, str(x_true), code, suggested_stars=3, archetype_id=pick)

    # Archetype 2: Combined/Weighted mean of two groups (classic IPST A-Level statistics)
    # Redraw until the combined mean has at most 2 decimals, so the stated answer is exact (not rounded)
    for _ in range(200):
        n1 = rng.choice([20, 25, 30])
        n2 = rng.choice([10, 15, 20])
        m1 = rng.randint(55, 72)
        m2 = m1 + rng.choice([6, 9, 12, 15])
        total_n = n1 + n2
        total_sum = n1 * m1 + n2 * m2
        combined = sp.Rational(total_sum, total_n)
        if (combined * 100).q == 1:
            break
    ans_str = str(int(combined)) if combined.q == 1 else f"{float(combined):.2f}".rstrip("0").rstrip(".")
    code = (
        f"n1, n2, m1, m2 = sp.Integer({n1}), sp.Integer({n2}), sp.Integer({m1}), sp.Integer({m2})\n"
        f"ANSWER = (n1*m1 + n2*m2) / (n1 + n2)\n"
        f"assert ANSWER > 0"
    )
    desc = (
        f"นักเรียนห้อง ก จำนวน {n1} คน มีคะแนนสอบเฉลี่ย {m1} คะแนน "
        f"และห้อง ข จำนวน {n2} คน มีคะแนนสอบเฉลี่ย {m2} คะแนน "
        f"จงหาคะแนนสอบเฉลี่ยรวมของนักเรียนทั้งสองห้อง (คำตอบแน่นอน = {ans_str}, 3 ดาว)"
    )
    return MathSeed("statistics", desc, ans_str, code, suggested_stars=3, archetype_id=pick)


def _seed_prob_distributions(rng: random.Random, exclude: set[str] | None = None) -> MathSeed:
    excl = exclude or set()
    opts = [a for a in ("prob_dist_binomial_ev_var", "prob_dist_discrete_pmf") if a not in excl] or [
        "prob_dist_binomial_ev_var",
        "prob_dist_discrete_pmf",
    ]
    pick = rng.choice(opts)
    if pick == "prob_dist_binomial_ev_var":
        # Binomial expected value & variance: E(X) = n*p, Var(X) = n*p*(1-p)
        # p has denominator 2, 4 or 5 so every asked quantity has a terminating decimal (exact answer).
        n = rng.choice([8, 10, 12, 16, 20, 24, 25, 30, 40, 50, 60, 100])
        p_num, p_den = rng.choice([(1, 2), (1, 5), (2, 5), (3, 5), (4, 5), (1, 4), (3, 4)])
        ask = rng.choice(["ev_plus_var", "var", "ex2", "ev_minus_var"])
        ask_py, ask_th = {
            "ev_plus_var": ("n*p + n*p*(1 - p)", "ผลบวกของค่าคาดหมาย E(X) กับความแปรปรวน Var(X)"),
            "var": ("n*p*(1 - p)", "ความแปรปรวน Var(X)"),
            "ex2": ("n*p*(1 - p) + (n*p)**2", "ค่าของ E(X^2)"),
            "ev_minus_var": ("n*p - n*p*(1 - p)", "ผลต่าง E(X) - Var(X)"),
        }[ask]
        total = sp.sympify(ask_py, locals={"n": sp.Integer(n), "p": sp.Rational(p_num, p_den)})
        ans_str = _format_clean_number(float(total), total.q == 1)
        code = (
            f"n, p = sp.Integer({n}), sp.Rational({p_num}, {p_den})\n"
            f"assert 0 < p < 1 and n > 0\n"
            f"ANSWER = {ask_py}"
        )
        desc = (
            f"ตัวแปรสุ่ม X มีการแจกแจงทวินาม B(n={n}, p={p_num}/{p_den}) "
            f"จงหา{ask_th} (คำตอบแน่นอน = {ans_str})"
        )
        return MathSeed("prob_distributions", desc, ans_str, code, suggested_stars=3, archetype_id=pick)

    # Archetype 2: Discrete random variable PMF with unknown c (P(X=x) = c*x for x in {1,2,3,4}) -> E(10X)
    # Sum_{x=1..4} c*x = 10c = 1 -> c = 1/10, E(X) = (1+4+9+16)/10 = 3 -> E(k*X + m) = 3k + m
    k_scale = rng.choice([4, 5, 6, 8, 10])
    m_shift = rng.randint(2, 12)
    ans = 3 * k_scale + m_shift
    code = (
        f"c = sp.Symbol('c', positive=True)\n"
        f"c_val = sp.solve(sp.Eq(sum(c * x for x in [1, 2, 3, 4]), 1), c)[0]\n"
        f"ex = sum(x * (c_val * x) for x in [1, 2, 3, 4])\n"
        f"ANSWER = {k_scale} * ex + {m_shift}\n"
        f"assert ANSWER > 0"
    )
    desc = (
        f"กำหนดตัวแปรสุ่มไม่ต่อเนื่อง X มีฟังก์ชันความน่าจะเป็น P(X = x) = cx สำหรับ x = 1, 2, 3, 4 "
        f"(โดย c เป็นค่าคงตัวบวก) จงหาค่าคาดหมาย E({k_scale}X + {m_shift}) (คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("prob_distributions", desc, str(ans), code, suggested_stars=3, archetype_id=pick)


def _seed_counting(rng: random.Random, exclude: set[str] | None = None) -> MathSeed:
    excl = exclude or set()
    opts = [a for a in ("count_committee", "count_binomial_coeff") if a not in excl] or [
        "count_committee",
        "count_binomial_coeff",
    ]
    pick = rng.choice(opts)
    if pick == "count_committee":
        men = rng.randint(5, 7)
        women = rng.randint(4, 6)
        pick_m = rng.randint(2, 3)
        pick_w = rng.randint(2, 3)
        ans = int(sp.binomial(men, pick_m) * sp.binomial(women, pick_w))
        code = (
            f"men, women, pm, pw = {men}, {women}, {pick_m}, {pick_w}\n"
            f"assert 0 <= pm <= men and 0 <= pw <= women\n"
            f"ANSWER = sp.binomial(men, pm) * sp.binomial(women, pw)"
        )
        desc = (
            f"มีผู้สมัครชาย {men} คน และหญิง {women} คน ต้องการคัดเลือกคณะกรรมการ {pick_m + pick_w} คน "
            f"โดยต้องมีชาย {pick_m} คน และหญิง {pick_w} คน จะมีวิธีเลือกได้ทั้งหมดกี่วิธี (คำตอบแน่นอน = {ans})"
        )
        return MathSeed("counting", desc, str(ans), code, suggested_stars=3, archetype_id=pick)

    # Archetype 2: Binomial theorem coefficient of x^k in (a*x + b)^n
    n = rng.choice([4, 5, 6, 7, 8])
    k = rng.randint(1, n - 1)
    a = rng.choice([1, 2, 3])
    b = rng.choice([-3, -2, -1, 1, 2, 3])
    ans = int(sp.binomial(n, k) * (a**k) * (b ** (n - k)))
    a_tex = "" if a == 1 else str(a)
    b_tex = f"+ {b}" if b > 0 else f"- {abs(b)}"
    code = (
        f"x = sp.Symbol('x')\n"
        f"ANSWER = sp.expand(({a}*x + ({b}))**{n}).coeff(x, {k})\n"
        f"assert ANSWER != 0"
    )
    desc = (
        f"จงหาสัมประสิทธิ์ของพจน์ $x^{k}$ จากการกระจาย $({a_tex}x {b_tex})^{n}$ "
        f"(ใช้ทฤษฎีบททวินาม; คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("counting", desc, str(ans), code, suggested_stars=3, archetype_id=pick)


def _seed_probability(rng: random.Random, exclude: set[str] | None = None) -> MathSeed:
    red = rng.randint(3, 8)
    blue = rng.randint(2, 7)
    total = red + blue
    ask = rng.choice(["both_red", "both_blue", "one_each", "at_least_one_red"])
    fav_py = {
        "both_red": "sp.binomial(red, 2)",
        "both_blue": "sp.binomial(blue, 2)",
        "one_each": "red * blue",
        "at_least_one_red": "sp.binomial(total, 2) - sp.binomial(blue, 2)",
    }[ask]
    ask_th = {
        "both_red": "ได้ลูกบอลสีแดงทั้ง 2 ลูก",
        "both_blue": "ได้ลูกบอลสีน้ำเงินทั้ง 2 ลูก",
        "one_each": "ได้ลูกบอลสีแดง 1 ลูกและสีน้ำเงิน 1 ลูก",
        "at_least_one_red": "ได้ลูกบอลสีแดงอย่างน้อย 1 ลูก",
    }[ask]
    fav = sp.sympify(fav_py.replace("sp.", ""), locals={"red": red, "blue": blue, "total": total, "binomial": sp.binomial})
    prob = sp.Rational(int(fav), int(sp.binomial(total, 2)))
    ans_str = _frac_str(prob)
    code = (
        f"red, blue = {red}, {blue}\n"
        f"total = red + blue\n"
        f"ANSWER = sp.Rational({fav_py}, sp.binomial(total, 2))\n"
        f"assert 0 < ANSWER < 1"
    )
    desc = (
        f"กล่องใบหนึ่งมีลูกบอลสีแดง {red} ลูก และสีน้ำเงิน {blue} ลูก สุ่มหยิบพร้อมกัน 2 ลูก "
        f"จงหาความน่าจะเป็นที่จะ{ask_th} (คำตอบแน่นอน = {ans_str})"
    )
    return MathSeed("probability", desc, ans_str, code, suggested_stars=2, archetype_id="prob_two_red_balls")


def _seed_calculus(rng: random.Random, exclude: set[str] | None = None) -> MathSeed:
    excl = exclude or set()
    opts = [a for a in ("calc_tangent_slope", "calc_definite_area", "calc_limit_cont") if a not in excl] or [
        "calc_tangent_slope",
        "calc_definite_area",
        "calc_limit_cont",
    ]
    pick = rng.choice(opts)
    if pick == "calc_tangent_slope":
        a = rng.randint(2, 5)
        b = rng.randint(1, 6)
        x0 = rng.randint(2, 4)
        ans = 3 * (x0**2) + 2 * a * x0 + b
        code = (
            f"x = sp.Symbol('x', real=True)\n"
            f"f = x**3 + {a}*x**2 + {b}*x + 5\n"
            f"ANSWER = sp.diff(f, x).subs(x, {x0})\n"
            f"assert ANSWER > 0"
        )
        desc = (
            f"กำหนดเส้นโค้ง y = x^3 + {a}x^2 + {b}x + 5 "
            f"จงหาความชันของเส้นสัมผัสเส้นโค้งที่จุด x = {x0} (คำตอบแน่นอน = {ans}, 3 ดาว)"
        )
        return MathSeed("calculus", desc, str(ans), code, suggested_stars=3, archetype_id=pick)

    if pick == "calc_definite_area":
        a = rng.randint(1, 3)
        b = rng.randint(1, 4)
        c = rng.randint(1, 5)
        u = rng.randint(2, 4)
        ans = a * (u**3) + b * (u**2) + c * u
        code = (
            f"x = sp.Symbol('x', real=True)\n"
            f"f = {3 * a}*x**2 + {2 * b}*x + {c}\n"
            f"ANSWER = sp.integrate(f, (x, 0, {u}))\n"
            f"assert ANSWER > 0"
        )
        desc = (
            f"จงหาพื้นที่ปิดล้อมด้วยเส้นโค้ง y = {3 * a}x^2 + {2 * b}x + {c}, แกน X, "
            f"เส้นตรง x = 0 และ x = {u} (คำตอบแน่นอน = {ans}, 3-4 ดาว)"
        )
        return MathSeed("calculus", desc, str(ans), code, suggested_stars=4, archetype_id=pick)

    # Archetype 3: Limit continuity with guaranteed POSITIVE b_true > 0
    # f(x) = (x - c)(x + d)/(x - c) for x != c, f(c) = m*c + b  ->  b = c + d - m*c
    c = rng.randint(1, 7)
    d = rng.choice([v for v in range(-4, 8) if v != -c])
    m = rng.choice([1, 2, 3])
    b_true = c + d - m * c
    lin = d - c
    const = -c * d
    num_tex = "x^2" + (f" {'+' if lin > 0 else '-'} {'' if abs(lin) == 1 else abs(lin)}x" if lin else "") + (
        f" {'+' if const > 0 else '-'} {abs(const)}" if const else ""
    )
    m_tex = "" if m == 1 else str(m)
    code = (
        f"x, b = sp.symbols('x b')\n"
        f"lim_val = sp.limit((x**2 + ({lin})*x + ({const})) / (x - {c}), x, {c})\n"
        f"sol_b = sp.solve(sp.Eq({m}*x + b, lim_val).subs(x, {c}), b)\n"
        f"assert len(sol_b) == 1\n"
        f"ANSWER = sol_b[0]"
    )
    desc = (
        f"กำหนดฟังก์ชัน f(x) = ({num_tex})/(x - {c}) เมื่อ x != {c} และ f(x) = {m_tex}x + b เมื่อ x = {c} "
        f"ถ้า f ต่อเนื่องที่ x = {c} จงหาค่าของ b (คำตอบแน่นอน = {b_true}, 3 ดาว)"
    )
    return MathSeed("calculus", desc, str(b_true), code, suggested_stars=3, archetype_id=pick)


# ---------------------------------------------------------------------------
# Sub-skill archetypes added 2026-12 so every syllabus sub-skill has a seed that actually fits it
# (before this, seeds were chosen by chapter and the LLM had to blend e.g. a conjugate-root seed into a
# De Moivre slot). Each function returns ONE archetype; the registry below says which sub-skill(s) it fits.
# ---------------------------------------------------------------------------


def _frac_str(val: sp.Rational) -> str:
    val = sp.Rational(val)
    return str(int(val)) if val.q == 1 else f"{val.p}/{val.q}"


def _seed_sets_power_set_diff(rng: random.Random) -> MathSeed:
    n_a = rng.randint(3, 8)
    k = rng.randint(1, n_a - 1)
    if rng.random() < 0.5:
        ans = 2**n_a - 2**k
        code = (
            f"n_a, n_ab = {n_a}, {k}\n"
            f"assert 0 < n_ab < n_a\n"
            f"ANSWER = sp.Integer(2**n_a - 2**n_ab)"
        )
        desc = (
            f"กำหนดเซต A และ B โดย n(A) = {n_a} และ n(A ∩ B) = {k} "
            f"-> จงหาจำนวนสมาชิกของ P(A) - P(B) (เซตย่อยของ A ที่ไม่เป็นเซตย่อยของ B; "
            f"คำตอบแน่นอน = {ans}, ใช้ P(A) ∩ P(B) = P(A ∩ B), 3 ดาว)"
        )
    else:
        n_b = rng.randint(k + 1, 8)
        ans = 2**n_a + 2**n_b - 2**k
        code = (
            f"n_a, n_b, n_ab = {n_a}, {n_b}, {k}\n"
            f"assert 0 < n_ab < min(n_a, n_b)\n"
            f"ANSWER = sp.Integer(2**n_a + 2**n_b - 2**n_ab)"
        )
        desc = (
            f"กำหนดเซต A และ B โดย n(A) = {n_a}, n(B) = {n_b} และ n(A ∩ B) = {k} "
            f"-> จงหาจำนวนสมาชิกของ P(A) ∪ P(B) "
            f"(คำตอบแน่นอน = {ans}, ใช้ P(A) ∩ P(B) = P(A ∩ B), 3 ดาว)"
        )
    return MathSeed("sets", desc, str(ans), code, suggested_stars=3, archetype_id="sets_power_set_diff")


_TAUT_BANK = (
    ("(not p) or (p or q)", "p \\rightarrow (p \\lor q)"),
    ("(not (p and q)) or p", "(p \\land q) \\rightarrow p"),
    ("((not p) or q) == (q or (not p))", "(p \\rightarrow q) \\leftrightarrow (\\sim q \\rightarrow \\sim p)"),
    ("(not (((not p) or q) and p)) or q", "[(p \\rightarrow q) \\land p] \\rightarrow q"),
    ("(not (((not p) or q) and ((not q) or r))) or ((not p) or r)", "[(p \\rightarrow q) \\land (q \\rightarrow r)] \\rightarrow (p \\rightarrow r)"),
    ("(not ((not p) or q)) or ((not q) or p)", "(p \\rightarrow q) \\rightarrow (q \\rightarrow p)"),
    ("(not (p or q)) or (p and q)", "(p \\lor q) \\rightarrow (p \\land q)"),
    ("(not (p and q)) == ((not p) and (not q))", "\\sim(p \\land q) \\leftrightarrow (\\sim p \\land \\sim q)"),
    ("(not (p and (not q))) or r", "(p \\land \\sim q) \\rightarrow r"),
    ("(not ((not p) or q)) or ((not p) or (not q))", "(p \\rightarrow q) \\rightarrow (\\sim p \\lor \\sim q)"),
)


def _seed_logic_tautology_count(rng: random.Random) -> MathSeed:
    import itertools

    picks = rng.sample(_TAUT_BANK, 4)
    ans = 0
    for py, _ in picks:
        if all(eval(py, {}, {"p": p, "q": q, "r": r}) for p, q, r in itertools.product([True, False], repeat=3)):  # noqa: S307 - fixed bank
            ans += 1
    forms = ", ".join(f"({'กขคง'[i]}) ${tex}$" for i, (_, tex) in enumerate(picks))
    exprs = ", ".join(f"lambda p, q, r: {py}" for py, _ in picks)
    code = (
        f"import itertools\n"
        f"forms = [{exprs}]\n"
        f"rows = list(itertools.product([True, False], repeat=3))\n"
        f"ANSWER = sp.Integer(sum(1 for f in forms if all(f(*row) for row in rows)))\n"
        f"assert 0 <= ANSWER <= 4"
    )
    desc = (
        f"พิจารณารูปแบบของประพจน์ 4 รูปแบบต่อไปนี้: {forms} "
        f"-> ถามว่ามีกี่รูปแบบที่เป็นสัจนิรันดร์ (ใช้ตัวเลือก 0, 1, 2, 3, 4 เท่านั้น; คำตอบแน่นอน = {ans}, 3-4 ดาว)"
    )
    return MathSeed("logic", desc, str(ans), code, suggested_stars=3, archetype_id="logic_tautology_count")


def _seed_logic_quantifier_count(rng: random.Random) -> MathSeed:
    lo = rng.choice([-2, -1])
    hi = rng.choice([2, 3])
    dom = list(range(lo, hi + 1))
    a = rng.randint(-3, 1)
    b = rng.choice([1, 4, 9])
    c = rng.randint(1, 3)
    bank = [
        (f"all(x**2 + ({a}) > 0 for x in U)", f"\\forall x[x^2 + ({a}) > 0]"),
        (f"any(x**2 == {b} for x in U)", f"\\exists x[x^2 = {b}]"),
        ("all(any(x + y == 0 for y in U) for x in U)", "\\forall x \\exists y[x + y = 0]"),
        ("any(all(x * y == y for y in U) for x in U)", "\\exists x \\forall y[xy = y]"),
        (f"all(x + {c} > x**2 for x in U)", f"\\forall x[x + {c} > x^2]"),
        ("any(all(x <= y for y in U) for x in U)", "\\exists x \\forall y[x \\le y]"),
    ]
    picks = rng.sample(bank, 4)
    ans = sum(1 for py, _ in picks if eval(py, {"all": all, "any": any, "U": dom}))  # noqa: S307 - fixed bank
    forms = ", ".join(f"({'กขคง'[i]}) ${tex}$" for i, (_, tex) in enumerate(picks))
    checks = ", ".join(py for py, _ in picks)
    code = (
        f"U = {dom}\n"
        f"vals = [{checks}]\n"
        f"ANSWER = sp.Integer(sum(1 for v in vals if v))\n"
        f"assert 0 <= ANSWER <= 4"
    )
    desc = (
        f"กำหนดเอกภพสัมพัทธ์ $U = \\{{{', '.join(str(x) for x in dom)}\\}}$ พิจารณาข้อความ 4 ข้อ: {forms} "
        f"-> ถามว่ามีข้อความที่มีค่าความจริงเป็นจริงกี่ข้อ (ใช้ตัวเลือก 0, 1, 2, 3, 4 เท่านั้น; คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("logic", desc, str(ans), code, suggested_stars=3, archetype_id="logic_quantifier_count")


def _seed_real_abs_sum_count(rng: random.Random) -> MathSeed:
    p = rng.randint(-4, 1)
    q = p + rng.randint(2, 5)
    c = (q - p) + 2 * rng.randint(1, 3)
    ints = [x for x in range(p - c, q + c + 1) if abs(x - p) + abs(x - q) <= c]
    ans = len(ints)
    code = (
        f"ints = [x for x in range({p - c - 2}, {q + c + 3}) if abs(x - ({p})) + abs(x - ({q})) <= {c}]\n"
        f"assert len(ints) > 0\n"
        f"ANSWER = sp.Integer(len(ints))"
    )
    desc = (
        f"จงหาจำนวนของจำนวนเต็ม x ทั้งหมดที่สอดคล้องอสมการ |x - ({p})| + |x - ({q})| <= {c} "
        f"(แบ่งช่วงตามจุด {p} และ {q}; คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("real_numbers", desc, str(ans), code, suggested_stars=3, archetype_id="real_abs_sum_count")


def _seed_func_piecewise_tariff(rng: random.Random) -> MathSeed:
    u1 = rng.choice([50, 100])
    u2 = u1 + rng.choice([50, 100])
    r1, r2, r3 = rng.choice([(2, 3, 5), (3, 4, 6), (2, 4, 7)])
    used = u2 + rng.randint(2, 8) * 10
    ans = r1 * u1 + r2 * (u2 - u1) + r3 * (used - u2)
    code = (
        f"x = sp.Symbol('x', positive=True)\n"
        f"f = sp.Piecewise(({r1}*x, x <= {u1}), ({r1 * u1} + {r2}*(x - {u1}), x <= {u2}), ({r1 * u1 + r2 * (u2 - u1)} + {r3}*(x - {u2}), True))\n"
        f"ANSWER = f.subs(x, {used})\n"
        f"assert ANSWER > 0"
    )
    desc = (
        f"ค่าไฟฟ้าคิดแบบขั้นบันได: {u1} หน่วยแรกหน่วยละ {r1} บาท, หน่วยที่ {u1 + 1} ถึง {u2} หน่วยละ {r2} บาท, "
        f"ส่วนที่เกิน {u2} หน่วย หน่วยละ {r3} บาท ถ้าบ้านหลังหนึ่งใช้ไฟฟ้า {used} หน่วย ต้องจ่ายค่าไฟกี่บาท "
        f"(เขียนเป็นฟังก์ชันเป็นช่วง; คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("functions", desc, str(ans), code, suggested_stars=3, archetype_id="func_piecewise_tariff")


def _seed_expo_doubling_time(rng: random.Random) -> MathSeed:
    period = rng.choice([2, 3, 4, 5, 6])
    n0 = rng.choice([100, 200, 500, 1000])
    k = rng.randint(3, 6)
    target = n0 * 2**k
    ans = k * period
    code = (
        f"t = sp.Symbol('t', positive=True)\n"
        f"sols = sp.solve(sp.Eq({n0} * 2**(t / {period}), {target}), t)\n"
        f"assert len(sols) == 1\n"
        f"ANSWER = sp.nsimplify(sols[0])"
    )
    desc = (
        f"แบคทีเรียชนิดหนึ่งมีจำนวนเพิ่มเป็น 2 เท่าทุก ๆ {period} ชั่วโมง ตามแบบจำลอง N(t) = {n0}·2^(t/{period}) "
        f"เมื่อเริ่มต้นมี {n0} ตัว จะใช้เวลากี่ชั่วโมงจึงมีแบคทีเรีย {target} ตัว (คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("expo_log", desc, str(ans), code, suggested_stars=3, archetype_id="expo_doubling_time")


def _seed_complex_demoivre_power(rng: random.Random) -> MathSeed:
    # (z as LaTeX, z as SymPy code, allowed powers giving integer a and b)
    z_tex, z_code, powers = rng.choice(
        [
            ("1 + i", "1 + sp.I", (3, 4, 5, 6, 7, 8, 10)),
            ("1 - i", "1 - sp.I", (3, 4, 5, 6, 7, 8)),
            ("-1 + i", "-1 + sp.I", (3, 4, 5, 6, 7, 8)),
            ("\\sqrt{3} + i", "sp.sqrt(3) + sp.I", (3, 6, 9)),
            ("\\sqrt{3} - i", "sp.sqrt(3) - sp.I", (3, 6, 9)),
            ("1 + \\sqrt{3}i", "1 + sp.sqrt(3)*sp.I", (3, 6, 9)),
            ("-1 + \\sqrt{3}i", "-1 + sp.sqrt(3)*sp.I", (3, 6)),
        ]
    )
    n = rng.choice(powers)
    w = sp.expand(sp.sympify(z_code.replace("sp.", ""), locals={"I": sp.I, "sqrt": sp.sqrt}) ** n)
    ask_py, ask_tex = rng.choice([("a + b", "a + b"), ("a - b", "a - b"), ("b - a", "b - a"), ("2*a + b", "2a + b")])
    ans = int(sp.sympify(ask_py, locals={"a": sp.re(w), "b": sp.im(w)}))
    code = (
        f"z = {z_code}\n"
        f"w = sp.expand(z**{n})\n"
        f"a, b = sp.re(w), sp.im(w)\n"
        f"assert a.is_integer and b.is_integer\n"
        f"ANSWER = {ask_py}"
    )
    desc = (
        f"กำหนด $z = {z_tex}$ ถ้า $z^{{{n}}} = a + bi$ เมื่อ a, b เป็นจำนวนจริง "
        f"จงหาค่าของ ${ask_tex}$ (ใช้รูปเชิงขั้วและทฤษฎีบทเดอมัวร์; คำตอบแน่นอน = {ans}, 3-4 ดาว)"
    )
    return MathSeed("complex_numbers", desc, str(ans), code, suggested_stars=4, archetype_id="complex_demoivre_power")


def _seed_complex_nth_roots_quadrant(rng: random.Random) -> MathSeed:
    n = rng.choice([5, 6, 7, 8, 9, 10, 11, 12])
    r = rng.choice([1, 2]) if n <= 8 else 1
    sign = rng.choice([1, -1])
    rhs = sign * r**n
    quad = rng.choice([1, 2, 3, 4])
    sx, sy = {1: (1, 1), 2: (-1, 1), 3: (-1, -1), 4: (1, -1)}[quad]
    phase = 0 if sign > 0 else sp.pi
    roots = [r * sp.exp(sp.I * (phase + 2 * sp.pi * k) / n) for k in range(n)]
    ans = sum(1 for z in roots if sx * sp.re(z).evalf() > 1e-9 and sy * sp.im(z).evalf() > 1e-9)
    quad_th = {1: "ส่วนจริงบวกและส่วนจินตภาพบวก", 2: "ส่วนจริงลบและส่วนจินตภาพบวก",
               3: "ส่วนจริงลบและส่วนจินตภาพลบ", 4: "ส่วนจริงบวกและส่วนจินตภาพลบ"}[quad]
    code = (
        f"phase = {'0' if sign > 0 else 'sp.pi'}\n"
        f"roots = [sp.Integer({r}) * sp.exp(sp.I * (phase + 2 * sp.pi * k) / {n}) for k in range({n})]\n"
        f"assert all(sp.Abs(sp.N(w**{n} - ({rhs}))) < 1e-6 for w in roots)\n"
        f"ANSWER = sp.Integer(sum(1 for w in roots if ({sx})*sp.re(w).evalf() > 1e-9 and ({sy})*sp.im(w).evalf() > 1e-9))"
    )
    desc = (
        f"พิจารณาคำตอบทั้งหมดของสมการ $z^{{{n}}} = {rhs}$ ในระบบจำนวนเชิงซ้อน "
        f"จงหาจำนวนคำตอบที่อยู่ในจตุภาคที่ {quad} ({quad_th} ไม่นับที่อยู่บนแกน; "
        f"ใช้รากที่ n แบบเชิงขั้ว; คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("complex_numbers", desc, str(ans), code, suggested_stars=3, archetype_id="complex_nth_roots_quadrant")


def _seed_mat_transpose_trace(rng: random.Random) -> MathSeed:
    a = [[rng.randint(-3, 5) for _ in range(2)] for _ in range(2)]
    b = [[rng.randint(-3, 5) for _ in range(2)] for _ in range(2)]
    k = rng.choice([2, 3])
    m = sp.Matrix(a) * sp.Matrix(b).T + k * sp.Matrix(a).T
    ans = int(m.trace())
    code = (
        f"A = sp.Matrix({a})\n"
        f"B = sp.Matrix({b})\n"
        f"ANSWER = (A * B.T + {k} * A.T).trace()"
    )
    desc = (
        f"กำหนดเมทริกซ์ A = {a} และ B = {b} (เขียนเป็นเมทริกซ์ 2x2 แถวต่อแถว) "
        f"จงหาผลบวกของสมาชิกในแนวทแยงหลักของ AB^t + {k}A^t (คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("matrices", desc, str(ans), code, suggested_stars=3, archetype_id="mat_transpose_trace")


def _seed_seq_telescoping_sum(rng: random.Random) -> MathSeed:
    n = rng.randint(5, 19)
    t = rng.randint(1, 3)
    m = t * (n + 1)
    ans = t * n
    code = (
        f"k = sp.Symbol('k', integer=True, positive=True)\n"
        f"ANSWER = sp.simplify(sp.summation({m} / (k * (k + 1)), (k, 1, {n})))\n"
        f"assert ANSWER == {ans}"
    )
    desc = (
        f"จงหาค่าของ $\\sum_{{k=1}}^{{{n}}} \\frac{{{m}}}{{k(k+1)}}$ "
        f"(ใช้ผลต่างกลุ่มเศษส่วนย่อยแบบ telescoping; คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("sequences_series", desc, str(ans), code, suggested_stars=3, archetype_id="seq_telescoping_sum")


def _seed_seq_sigma_poly(rng: random.Random) -> MathSeed:
    n = rng.randint(6, 15)
    p = rng.randint(1, 5)
    q = rng.randint(1, 6)
    ans = n * (n + 1) * (2 * n + 1) // 6 + p * n * (n + 1) // 2 + q * n
    code = (
        f"k = sp.Symbol('k', integer=True, positive=True)\n"
        f"ANSWER = sp.summation(k**2 + {p}*k + {q}, (k, 1, {n}))"
    )
    desc = (
        f"จงหาค่าของ $\\sum_{{k=1}}^{{{n}}} (k^2 + {p}k + {q})$ "
        f"(ใช้สูตรผลบวก k และ k^2; คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("sequences_series", desc, str(ans), code, suggested_stars=3, archetype_id="seq_sigma_poly")


def _seed_seq_annuity(rng: random.Random) -> MathSeed:
    # Rates 2/4/5% keep A*(g-1)/r a terminating 2-decimal number when g has 4 decimals and A is a multiple of 100.
    rate_pct = rng.choice([2, 4, 5])
    years = rng.choice([4, 5, 6, 8, 10, 12])
    factor = f"{(sp.Rational(100 + rate_pct, 100) ** years).evalf(30):.4f}"
    dep = rng.choice([100, 200, 300, 400, 500, 600, 800, 1000, 1200, 1500])
    val = sp.Rational(dep) * (sp.Rational(factor) - 1) / sp.Rational(rate_pct, 100)
    ans = _format_clean_number(float(val), val.q == 1)
    code = (
        f"A, r, g = sp.Integer({dep}), sp.Rational({rate_pct}, 100), sp.Rational('{factor}')\n"
        f"ANSWER = A * (g - 1) / r\n"
        f"assert ANSWER > A * {years}"
    )
    desc = (
        f"ฝากเงินทุกสิ้นปี ปีละ {dep} บาท เป็นเวลา {years} ปี ได้ดอกเบี้ย {rate_pct}% ต่อปี ทบต้นทุกปี "
        f"กำหนดให้ (1.{rate_pct:02d})^{years} ≈ {factor} จงหาเงินรวมเมื่อสิ้นปีที่ {years} (บาท) "
        f"(มูลค่าอนาคตของค่างวด; คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("sequences_series", desc, ans, code, suggested_stars=3, archetype_id="seq_annuity_future_value")


def _seed_geo_point_line_distance(rng: random.Random) -> MathSeed:
    for _ in range(200):
        a, b = rng.choice([(3, 4), (4, 3), (5, 12), (12, 5), (8, 15)])
        sb = rng.choice([1, -1])
        c = rng.randint(-20, 20)
        x0, y0 = rng.randint(-5, 6), rng.randint(-5, 6)
        num = abs(a * x0 + sb * b * y0 + c)
        den = int(math.isqrt(a * a + b * b))
        if num > 0 and num % den == 0:
            ans = num // den
            code = (
                f"x0, y0 = {x0}, {y0}\n"
                f"a, b, c = {a}, {sb * b}, {c}\n"
                f"ANSWER = sp.Abs(a*x0 + b*y0 + c) / sp.sqrt(a**2 + b**2)\n"
                f"assert ANSWER > 0"
            )
            desc = (
                f"จงหาระยะทางจากจุด ({x0}, {y0}) ไปยังเส้นตรง {a}x + ({sb * b})y + ({c}) = 0 "
                f"(คำตอบแน่นอน = {ans}, 2-3 ดาว)"
            )
            return MathSeed("analytic_geometry", desc, str(ans), code, suggested_stars=3, archetype_id="geo_point_line_distance")
    raise RuntimeError("Failed to build point-line distance seed")


def _seed_geo_circle_center_radius(rng: random.Random) -> MathSeed:
    h, k = rng.randint(-5, 5), rng.randint(-5, 5)
    r = rng.randint(2, 7)
    d, e, f = -2 * h, -2 * k, h * h + k * k - r * r
    ans = h + k + r
    code = (
        f"x, y = sp.symbols('x y', real=True)\n"
        f"D, E, F = {d}, {e}, {f}\n"
        f"h, k = -sp.Rational(D, 2), -sp.Rational(E, 2)\n"
        f"r = sp.sqrt(h**2 + k**2 - F)\n"
        f"assert r > 0\n"
        f"ANSWER = h + k + r"
    )
    desc = (
        f"วงกลมมีสมการ x^2 + y^2 + ({d})x + ({e})y + ({f}) = 0 มีจุดศูนย์กลาง (h, k) และรัศมี r "
        f"จงหาค่าของ h + k + r (ทำเป็นกำลังสองสมบูรณ์; คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("analytic_geometry", desc, str(ans), code, suggested_stars=3, archetype_id="geo_circle_center_radius")


def _seed_vec_linear_combo_norm(rng: random.Random) -> MathSeed:
    u = [rng.randint(-3, 4) for _ in range(3)]
    v = [rng.randint(-3, 4) for _ in range(3)]
    a, b = rng.choice([(2, 1), (2, -1), (3, -2), (3, 1), (2, 3)])
    w = [a * ui + b * vi for ui, vi in zip(u, v)]
    ans = sum(x * x for x in w)
    if ans == 0:
        u[0] += 1
        w = [a * ui + b * vi for ui, vi in zip(u, v)]
        ans = sum(x * x for x in w)
    code = (
        f"u = sp.Matrix({u})\n"
        f"v = sp.Matrix({v})\n"
        f"w = {a}*u + ({b})*v\n"
        f"ANSWER = w.dot(w)\n"
        f"assert ANSWER > 0"
    )
    desc = (
        f"กำหนดเวกเตอร์ u = ({u[0]}, {u[1]}, {u[2]}) และ v = ({v[0]}, {v[1]}, {v[2]}) "
        f"จงหาค่าของ |{a}u + ({b})v|^2 (คำตอบแน่นอน = {ans}, 2-3 ดาว)"
    )
    return MathSeed("vectors_3d", desc, str(ans), code, suggested_stars=3, archetype_id="vec_linear_combo_norm_sq")


def _seed_vec_dot_from_norms(rng: random.Random) -> MathSeed:
    a = rng.randint(3, 8)
    b = rng.randint(3, 8)
    for _ in range(50):
        d = rng.randint(-(a * b) + 1, a * b - 1)
        if d != 0:
            break
    s2 = a * a + b * b + 2 * d
    code = (
        f"a, b, s2 = sp.Integer({a}), sp.Integer({b}), sp.Integer({s2})\n"
        f"d = (s2 - a**2 - b**2) / 2\n"
        f"assert sp.Abs(d) < a*b\n"
        f"ANSWER = d"
    )
    desc = (
        f"กำหนดให้ |u| = {a}, |v| = {b} และ |u + v| = \\sqrt{{{s2}}} "
        f"จงหาค่าของ u · v (ใช้ |u + v|^2 = |u|^2 + 2u·v + |v|^2; คำตอบแน่นอน = {d}, 3 ดาว)"
    )
    return MathSeed("vectors_3d", desc, str(d), code, suggested_stars=3, archetype_id="vec_dot_from_norms")


def _seed_vec_scalar_projection(rng: random.Random) -> MathSeed:
    for _ in range(300):
        v, nv = rng.choice([((1, 2, 2), 3), ((2, 3, 6), 7), ((1, 4, 8), 9), ((2, 6, 9), 11), ((2, 1, 2), 3)])
        sgn = [rng.choice([1, -1]) for _ in range(3)]
        v = [c * s for c, s in zip(v, sgn)]
        u = [rng.randint(-4, 6) for _ in range(3)]
        dot = sum(x * y for x, y in zip(u, v))
        if dot > 0 and dot % nv == 0:
            ans = dot // nv
            code = (
                f"u = sp.Matrix({u})\n"
                f"v = sp.Matrix({v})\n"
                f"ANSWER = u.dot(v) / v.norm()\n"
                f"assert ANSWER > 0"
            )
            desc = (
                f"กำหนด u = ({u[0]}, {u[1]}, {u[2]}) และ v = ({v[0]}, {v[1]}, {v[2]}) "
                f"จงหาความยาวของภาพฉายของ u บน v (สเกลาร์ (u·v)/|v|; คำตอบแน่นอน = {ans}, 3 ดาว)"
            )
            return MathSeed("vectors_3d", desc, str(ans), code, suggested_stars=3, archetype_id="vec_scalar_projection")
    raise RuntimeError("Failed to build projection seed")


def _seed_stat_quartile_sum(rng: random.Random) -> MathSeed:
    n = rng.choice([11, 15, 19])
    data = sorted(rng.sample(range(10, 80), n))
    q1 = data[(n + 1) // 4 - 1]
    q3 = data[3 * (n + 1) // 4 - 1]
    shown = data[:]
    rng.shuffle(shown)
    ans = q1 + q3
    code = (
        f"data = sorted({shown})\n"
        f"n = len(data)\n"
        f"assert (n + 1) % 4 == 0\n"
        f"q1 = data[(n + 1)//4 - 1]\n"
        f"q3 = data[3*(n + 1)//4 - 1]\n"
        f"ANSWER = sp.Integer(q1 + q3)"
    )
    desc = (
        f"ข้อมูล {n} จำนวน (ยังไม่เรียง) คือ {', '.join(str(x) for x in shown)} "
        f"จงหาผลบวกของควอร์ไทล์ที่ 1 และควอร์ไทล์ที่ 3 (ตำแหน่ง Q_r = r(n+1)/4; คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("statistics", desc, str(ans), code, suggested_stars=3, archetype_id="stat_quartile_sum")


def _seed_stat_variance(rng: random.Random) -> MathSeed:
    for _ in range(100):
        devs = [rng.randint(-6, 6) for _ in range(4)]
        last = -sum(devs)
        if abs(last) <= 8:
            devs.append(last)
            break
    else:
        devs = [-4, -2, 0, 2, 4]
    mean = rng.randint(12, 40)
    data = [mean + d for d in devs]
    var = sp.Rational(sum(d * d for d in devs), 5)
    ans = _format_clean_number(float(var), var.q == 1)
    code = (
        f"data = [sp.Integer(v) for v in {data}]\n"
        f"m = sum(data) / len(data)\n"
        f"ANSWER = sum((v - m)**2 for v in data) / len(data)\n"
        f"assert ANSWER > 0"
    )
    desc = (
        f"ข้อมูลประชากร 5 จำนวนคือ {', '.join(str(x) for x in data)} "
        f"จงหาความแปรปรวนของข้อมูลชุดนี้ (หารด้วย N; คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed(
        "statistics", desc, ans, code, suggested_stars=3, archetype_id="stat_population_variance",
        ask_keywords=("ความแปรปรวน",),
    )


def _seed_stat_linear_transform(rng: random.Random) -> MathSeed:
    m = rng.randint(20, 60)
    s = rng.randint(3, 9)
    a = rng.choice([2, 3, -2, 4])
    b = rng.randint(5, 30)
    ans = a * m + b + abs(a) * s
    code = (
        f"m, s, a, b = sp.Integer({m}), sp.Integer({s}), sp.Integer({a}), sp.Integer({b})\n"
        f"ANSWER = (a*m + b) + sp.Abs(a)*s"
    )
    desc = (
        f"ข้อมูล x มีค่าเฉลี่ยเลขคณิต {m} และส่วนเบี่ยงเบนมาตรฐาน {s} ถ้า y = {a}x + {b} "
        f"จงหาผลบวกของค่าเฉลี่ยเลขคณิตของ y กับส่วนเบี่ยงเบนมาตรฐานของ y "
        f"(s_y = |a|·s_x; คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("statistics", desc, str(ans), code, suggested_stars=3, archetype_id="stat_linear_transform")


_Z_TABLE = {"1": "0.3413", "1.5": "0.4332", "2": "0.4772"}


def _seed_prob_normal_percent(rng: random.Random) -> MathSeed:
    z1, z2 = rng.choice([("1", "1"), ("1", "2"), ("2", "1"), ("1.5", "1"), ("1", "1.5"), ("2", "2")])
    mu = rng.randint(50, 70)
    sd = rng.choice([4, 5, 6, 8, 10])
    lo = sp.Rational(mu) - sp.Rational(z1) * sd
    hi = sp.Rational(mu) + sp.Rational(z2) * sd
    pct = (sp.Rational(_Z_TABLE[z1]) + sp.Rational(_Z_TABLE[z2])) * 100
    ans = _format_clean_number(float(pct), pct.q == 1)
    table = ", ".join(f"P(0 < Z < {z}) = {_Z_TABLE[z]}" for z in sorted({z1, z2}, key=float))
    code = (
        f"mu, sd = sp.Integer({mu}), sp.Integer({sd})\n"
        f"table = {{sp.Rational('{z1}'): sp.Rational('{_Z_TABLE[z1]}'), sp.Rational('{z2}'): sp.Rational('{_Z_TABLE[z2]}')}}\n"
        f"za = (mu - sp.Rational('{lo}')) / sd\n"
        f"zb = (sp.Rational('{hi}') - mu) / sd\n"
        f"ANSWER = (table[za] + table[zb]) * 100"
    )
    desc = (
        f"คะแนนสอบมีการแจกแจงปกติ ค่าเฉลี่ย {mu} คะแนน ส่วนเบี่ยงเบนมาตรฐาน {sd} คะแนน "
        f"กำหนด {table} จงหาร้อยละของผู้สอบที่ได้คะแนนระหว่าง {_format_clean_number(float(lo), lo.q == 1)} "
        f"ถึง {_format_clean_number(float(hi), hi.q == 1)} คะแนน (แปลงเป็นค่ามาตรฐาน z; คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("prob_distributions", desc, ans, code, suggested_stars=3, archetype_id="prob_normal_percent_between")


def _seed_count_digit_numbers(rng: random.Random) -> MathSeed:
    import itertools

    digits = sorted(rng.sample(range(0, 10), rng.choice([5, 6])))
    if 0 not in digits:
        digits[0] = 0
    length = rng.choice([3, 4])
    cond = rng.choice(["even", "gt"])
    perms = [p for p in itertools.permutations(digits, length) if p[0] != 0]
    if cond == "even":
        ans = sum(1 for p in perms if p[-1] % 2 == 0)
        cond_py = "p[-1] % 2 == 0"
        cond_th = "เป็นจำนวนคู่"
    else:
        bound = int(str(digits[2]) + "0" * (length - 1))
        ans = sum(1 for p in perms if int("".join(map(str, p))) > bound)
        cond_py = f"int(''.join(str(d) for d in p)) > {bound}"
        cond_th = f"มีค่ามากกว่า {bound}"
    code = (
        f"import itertools\n"
        f"digits = {digits}\n"
        f"perms = [p for p in itertools.permutations(digits, {length}) if p[0] != 0]\n"
        f"ANSWER = sp.Integer(sum(1 for p in perms if {cond_py}))\n"
        f"assert ANSWER > 0"
    )
    desc = (
        f"ใช้เลขโดด {', '.join(str(d) for d in digits)} สร้างจำนวน {length} หลัก โดยแต่ละหลักห้ามใช้เลขซ้ำ "
        f"จะสร้างจำนวนที่{cond_th}ได้ทั้งหมดกี่จำนวน (หลักแรกห้ามเป็น 0; แยกกรณีตามหลักที่มีเงื่อนไข; "
        f"คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("counting", desc, str(ans), code, suggested_stars=3, archetype_id="count_digit_numbers")


def _seed_count_circular_together(rng: random.Random) -> MathSeed:
    n = rng.randint(5, 9)
    kind = rng.choice(["two_together", "three_together", "two_apart", "line_two_together"])
    if kind == "two_together":
        ans = 2 * math.factorial(n - 2)
        expr, rule = "sp.factorial(n - 2) * 2", f"คน {n} คนนั่งรอบโต๊ะกลม โดยมี 2 คนที่ต้องนั่งติดกันเสมอ"
    elif kind == "three_together":
        ans = 6 * math.factorial(n - 3)
        expr, rule = "sp.factorial(n - 3) * sp.factorial(3)", f"คน {n} คนนั่งรอบโต๊ะกลม โดยมี 3 คนที่ต้องนั่งติดกันเป็นกลุ่มเดียวเสมอ"
    elif kind == "two_apart":
        ans = math.factorial(n - 1) - 2 * math.factorial(n - 2)
        expr, rule = "sp.factorial(n - 1) - 2 * sp.factorial(n - 2)", f"คน {n} คนนั่งรอบโต๊ะกลม โดยมี 2 คนที่ห้ามนั่งติดกัน"
    else:
        ans = 2 * math.factorial(n - 1)
        expr, rule = "sp.factorial(n - 1) * 2", f"คน {n} คนยืนเรียงแถวตรง โดยมี 2 คนที่ต้องยืนติดกันเสมอ"
    code = (
        f"n = {n}\n"
        f"ANSWER = {expr}"
    )
    desc = (
        f"{rule} จะจัดได้กี่วิธี "
        f"(การเรียงสับเปลี่ยนเชิงวงกลม (n-1)! / แถวตรง n!; คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("counting", desc, str(ans), code, suggested_stars=3, archetype_id="count_circular_together")


def _seed_count_word_arrangements(rng: random.Random) -> MathSeed:
    word = rng.choice([
        "SUCCESS", "BANANA", "LETTER", "COFFEE", "STATISTICS", "ADDRESS", "MISSISSIPPI", "PEPPER", "CANCEL",
        "BALLOON", "COMMITTEE", "ASSESS", "TOMATO", "PARALLEL", "REFERENCE", "ACCESS", "LEVEL", "AVOCADO",
    ])
    counts = {}
    for ch in word:
        counts[ch] = counts.get(ch, 0) + 1
    ans = math.factorial(len(word))
    for v in counts.values():
        ans //= math.factorial(v)
    code = (
        f"word = '{word}'\n"
        f"ANSWER = sp.factorial(len(word))\n"
        f"for ch in set(word):\n"
        f"    ANSWER = ANSWER / sp.factorial(word.count(ch))\n"
        f"assert ANSWER.is_integer"
    )
    desc = (
        f"นำตัวอักษรทั้งหมดของคำว่า {word} มาเรียงเป็นแถวตรง จะได้ทั้งหมดกี่แบบ "
        f"(เรียงสับเปลี่ยนของที่ซ้ำกัน; คำตอบแน่นอน = {ans}, 2-3 ดาว)"
    )
    return MathSeed("counting", desc, str(ans), code, suggested_stars=3, archetype_id="count_word_arrangements")


def _seed_prob_divisible_or(rng: random.Random) -> MathSeed:
    n = rng.choice([20, 24, 30, 36, 40, 48, 50, 60, 72, 80, 90, 100, 120])
    a, b = rng.choice([(2, 3), (3, 5), (2, 5), (4, 6), (3, 4), (2, 7), (3, 7), (4, 5), (5, 6), (6, 9), (4, 10)])
    fav = sum(1 for k in range(1, n + 1) if k % a == 0 or k % b == 0)
    prob = sp.Rational(fav, n)
    code = (
        f"N = {n}\n"
        f"fav = sum(1 for k in range(1, N + 1) if k % {a} == 0 or k % {b} == 0)\n"
        f"ANSWER = sp.Rational(fav, N)\n"
        f"assert 0 < ANSWER < 1"
    )
    desc = (
        f"สุ่มหยิบบัตร 1 ใบจากบัตรหมายเลข 1 ถึง {n} จงหาความน่าจะเป็นที่จะได้บัตรหมายเลขที่หารด้วย {a} ลงตัว "
        f"หรือหารด้วย {b} ลงตัว (ใช้ P(A ∪ B) = P(A) + P(B) - P(A ∩ B); คำตอบแน่นอน = {_frac_str(prob)})"
    )
    return MathSeed("probability", desc, _frac_str(prob), code, suggested_stars=3, archetype_id="prob_divisible_or")


def _seed_prob_conditional_table(rng: random.Random) -> MathSeed:
    a_b = rng.randint(8, 30)
    a_nb = rng.randint(8, 30)
    na_b = rng.randint(8, 30)
    na_nb = rng.randint(8, 30)
    prob = sp.Rational(a_b, a_b + na_b)
    code = (
        f"a_b, a_nb, na_b, na_nb = {a_b}, {a_nb}, {na_b}, {na_nb}\n"
        f"ANSWER = sp.Rational(a_b, a_b + na_b)\n"
        f"assert 0 < ANSWER < 1"
    )
    desc = (
        f"สำรวจนักเรียน {a_b + a_nb + na_b + na_nb} คน: ชอบคณิตและชอบฟิสิกส์ {a_b} คน, ชอบคณิตแต่ไม่ชอบฟิสิกส์ {a_nb} คน, "
        f"ไม่ชอบคณิตแต่ชอบฟิสิกส์ {na_b} คน, ไม่ชอบทั้งสองวิชา {na_nb} คน สุ่มนักเรียน 1 คน "
        f"ถ้าทราบว่าเขาชอบฟิสิกส์ จงหาความน่าจะเป็นที่เขาชอบคณิต (P(A|B); คำตอบแน่นอน = {_frac_str(prob)})"
    )
    return MathSeed("probability", desc, _frac_str(prob), code, suggested_stars=3, archetype_id="prob_conditional_table")


def _seed_calc_open_box_max(rng: random.Random) -> MathSeed:
    # Sheets whose optimal cut is an integer: squares 6k x 6k, rectangles 8k x 5k and 21 x 16.
    length, width = rng.choice([(6 * k, 6 * k) for k in range(1, 6)] + [(8 * k, 5 * k) for k in range(1, 5)] + [(21, 16)])
    x_s = sp.Symbol("x", positive=True)
    vol = x_s * (length - 2 * x_s) * (width - 2 * x_s)
    x_best = [c for c in sp.solve(sp.diff(vol, x_s), x_s) if 0 < c < sp.Rational(width, 2)][0]
    ask = rng.choice(["volume", "volume", "cut"])
    ans = int(vol.subs(x_s, x_best)) if ask == "volume" else int(x_best)
    sheet_th = (
        f"รูปสี่เหลี่ยมจัตุรัสยาวด้านละ {length} ซม." if length == width else f"รูปสี่เหลี่ยมผืนผ้ากว้าง {width} ซม. ยาว {length} ซม."
    )
    ask_th = "จงหาปริมาตรมากที่สุดของกล่อง (ลบ.ซม.)" if ask == "volume" else "ค่า x ที่ทำให้กล่องมีปริมาตรมากที่สุดเท่ากับกี่ ซม."
    code = (
        f"x = sp.Symbol('x', positive=True)\n"
        f"V = x * ({length} - 2*x) * ({width} - 2*x)\n"
        f"crit = [c for c in sp.solve(sp.diff(V, x), x) if 0 < c < sp.Rational({width}, 2)]\n"
        f"assert len(crit) == 1\n"
        f"ANSWER = {'V.subs(x, crit[0])' if ask == 'volume' else 'crit[0]'}"
    )
    desc = (
        f"แผ่นสังกะสี{sheet_th} ตัดมุมทั้งสี่ออกเป็นสี่เหลี่ยมจัตุรัสยาวด้านละ x ซม. "
        f"แล้วพับเป็นกล่องไม่มีฝา {ask_th} "
        f"(หาค่าสุดขีดด้วยอนุพันธ์; คำตอบแน่นอน = {ans}, 3-4 ดาว)"
    )
    return MathSeed("calculus", desc, str(ans), code, suggested_stars=4, archetype_id="calc_open_box_max")


# ---------------------------------------------------------------------------
# Second/third archetypes (2026-12-13) for high-weight sub-skills that had only one, so the same sub-skill
# does not come back as the same question shape every run.
# ---------------------------------------------------------------------------


def _signed(v: int, var: str = "") -> str:
    """Format ' + 3x' / ' - 3x' (empty for 0) for building polynomial text."""
    if v == 0:
        return ""
    mag = "" if (abs(v) == 1 and var) else str(abs(v))
    return f" {'+' if v > 0 else '-'} {mag}{var}"


def _seed_complex_conj_equation(rng: random.Random) -> MathSeed:
    a = rng.choice([v for v in range(-6, 7) if v != 0])
    b = rng.choice([v for v in range(-6, 7) if v != 0])
    m = rng.choice([2, 3, 4])
    s = rng.choice([1, -1])  # z + s*m*conj(z)
    re_rhs = (1 + s * m) * a
    im_rhs = (1 - s * m) * b
    ask_py, ask_th = rng.choice([("a**2 + b**2", "|z|^2"), ("a + b", "a + b เมื่อ z = a + bi"), ("a*b", "ab เมื่อ z = a + bi")])
    ans = int(sp.sympify(ask_py, locals={"a": sp.Integer(a), "b": sp.Integer(b)}))
    rhs_tex = f"{re_rhs}{_signed(im_rhs, 'i')}"
    code = (
        f"a, b = sp.symbols('a b', real=True)\n"
        f"z = a + b*sp.I\n"
        f"eq = sp.expand(z + ({s * m})*sp.conjugate(z) - ({re_rhs} + ({im_rhs})*sp.I))\n"
        f"sol = sp.solve([sp.re(eq), sp.im(eq)], [a, b], dict=True)\n"
        f"assert len(sol) == 1\n"
        f"a, b = sol[0][a], sol[0][b]\n"
        f"ANSWER = sp.Integer({ask_py})"
    )
    desc = (
        f"กำหนดจำนวนเชิงซ้อน z ที่สอดคล้องสมการ $z {'+' if s > 0 else '-'} {m}\\overline{{z}} = {rhs_tex}$ "
        f"จงหาค่าของ ${ask_th}$ (เทียบส่วนจริงและส่วนจินตภาพ; คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("complex_numbers", desc, str(ans), code, suggested_stars=3, archetype_id="complex_conj_equation")


def _seed_complex_division(rng: random.Random) -> MathSeed:
    wa, wb = rng.randint(-5, 6), rng.choice([v for v in range(-5, 6) if v != 0])
    dr, ds = rng.choice([(1, 1), (1, -1), (2, 1), (1, 2), (2, -1), (3, 1), (1, 3), (3, -2)])
    num = sp.expand((wa + wb * sp.I) * (dr + ds * sp.I))
    nr, ni = int(sp.re(num)), int(sp.im(num))
    ask_py, ask_th = rng.choice([("a + b", "a + b"), ("a - b", "a - b"), ("a**2 + b**2", "a^2 + b^2")])
    ans = int(sp.sympify(ask_py, locals={"a": sp.Integer(wa), "b": sp.Integer(wb)}))
    code = (
        f"w = sp.simplify(({nr} + ({ni})*sp.I) / ({dr} + ({ds})*sp.I))\n"
        f"a, b = sp.re(w), sp.im(w)\n"
        f"assert a.is_integer and b.is_integer\n"
        f"ANSWER = {ask_py}"
    )
    desc = (
        f"ถ้า $\\frac{{{nr}{_signed(ni, 'i')}}}{{{dr}{_signed(ds, 'i')}}} = a + bi$ เมื่อ a, b เป็นจำนวนจริง "
        f"จงหาค่าของ ${ask_th}$ (คูณด้วยสังยุคของตัวส่วน; คำตอบแน่นอน = {ans}, 2-3 ดาว)"
    )
    return MathSeed("complex_numbers", desc, str(ans), code, suggested_stars=3, archetype_id="complex_division_re_im")


def _seed_trig_eq_count(rng: random.Random) -> MathSeed:
    fn = rng.choice(["sin", "cos"])
    roots = rng.sample([sp.Integer(0), sp.Rational(1, 2), sp.Rational(-1, 2), sp.Integer(1), sp.Integer(-1)], 2)
    k1, k2 = roots
    # (2t - 2k1)(2t - 2k2) scaled to integer coefficients: 4t^2 - 4(k1+k2)t + 4k1k2
    A, B, C = 4, int(-4 * (k1 + k2)), int(4 * k1 * k2)
    g = math.gcd(math.gcd(A, abs(B)), abs(C)) or 1
    A, B, C = A // g, B // g, C // g
    upper = rng.choice([1, 2, 3])  # interval [0, upper*pi]
    x = sp.Symbol("x", real=True)
    f = getattr(sp, fn)
    sols = sp.solveset(A * f(x) ** 2 + B * f(x) + C, x, sp.Interval(0, upper * sp.pi))
    ans = len(list(sols))
    poly_tex = f"{'' if A == 1 else A}\\{fn}^2 x{_signed(B, chr(92) + fn + ' x')}{_signed(C)}"
    upper_tex = "\\pi" if upper == 1 else f"{upper}\\pi"
    code = (
        f"x = sp.Symbol('x', real=True)\n"
        f"sols = sp.solveset({A}*sp.{fn}(x)**2 + ({B})*sp.{fn}(x) + ({C}), x, sp.Interval(0, {upper}*sp.pi))\n"
        f"assert isinstance(sols, sp.FiniteSet)\n"
        f"ANSWER = sp.Integer(len(sols))"
    )
    desc = (
        f"จงหาจำนวนคำตอบของสมการ ${poly_tex} = 0$ เมื่อ $0 \\leq x \\leq {upper_tex}$ "
        f"(แยกตัวประกอบเป็นสมการกำลังสองของ {fn} x แล้วนับมุมในช่วง; คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("trigonometry", desc, str(ans), code, suggested_stars=3, archetype_id="trig_quadratic_eq_count")


def _seed_log_ineq_int(rng: random.Random) -> MathSeed:
    base = rng.choice([2, 3])
    c = rng.randint(1, 3 if base == 2 else 2)
    a = rng.randint(-3, 5)
    hi = a + base**c  # a < x < a + base^c
    ints = list(range(a + 1, hi))
    ask = rng.choice(["count", "sum"])
    ans = len(ints) if ask == "count" else sum(ints)
    flip = rng.random() < 0.5  # write it with base 1/b (inequality reverses)
    lhs = f"\\log_{{{base}}}(x{_signed(-a)})" if not flip else f"\\log_{{\\frac{{1}}{{{base}}}}}(x{_signed(-a)})"
    rel = f"< {c}" if not flip else f"> -{c}"
    code = (
        f"ints = [x for x in range({a - 5}, {hi + 5}) if x - ({a}) > 0 and sp.log(x - ({a}), {base}) < {c}]\n"
        f"assert len(ints) > 0\n"
        f"ANSWER = sp.Integer({'len(ints)' if ask == 'count' else 'sum(ints)'})"
    )
    desc = (
        f"จงหา{'จำนวนของ' if ask == 'count' else 'ผลบวกของ'}จำนวนเต็ม x ทั้งหมดที่สอดคล้องอสมการ ${lhs} {rel}$ "
        f"(ต้องรวมเงื่อนไขโดเมน x{_signed(-a)} > 0 ด้วย; คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("expo_log", desc, str(ans), code, suggested_stars=3, archetype_id="log_ineq_integer_count")


def _seed_expo_ineq_int(rng: random.Random) -> MathSeed:
    base = rng.choice([2, 3])
    p = rng.randint(-2, 3)
    lo_e = rng.randint(-1, 2)
    hi_e = lo_e + rng.randint(3, 6)
    # base^lo_e <= base^(x+p) < base^hi_e  ->  lo_e - p <= x < hi_e - p
    ints = list(range(lo_e - p, hi_e - p))
    ask = rng.choice(["count", "sum"])
    ans = len(ints) if ask == "count" else sum(ints)
    lo_v = sp.Integer(base) ** lo_e
    hi_v = sp.Integer(base) ** hi_e
    lo_tex = _frac_str(lo_v) if lo_v.q == 1 else f"\\frac{{1}}{{{lo_v.q}}}"
    code = (
        f"ints = [x for x in range(-20, 20) if sp.Rational({lo_v.p}, {lo_v.q}) <= sp.Integer({base})**(x + ({p})) < {int(hi_v)}]\n"
        f"assert len(ints) > 0\n"
        f"ANSWER = sp.Integer({'len(ints)' if ask == 'count' else 'sum(ints)'})"
    )
    desc = (
        f"จงหา{'จำนวนของ' if ask == 'count' else 'ผลบวกของ'}จำนวนเต็ม x ทั้งหมดที่สอดคล้องอสมการ "
        f"${lo_tex} \\leq {base}^{{x{_signed(p)}}} < {int(hi_v)}$ (ฐานมากกว่า 1 เครื่องหมายอสมการไม่กลับ; "
        f"คำตอบแน่นอน = {ans}, 2-3 ดาว)"
    )
    return MathSeed("expo_log", desc, str(ans), code, suggested_stars=3, archetype_id="expo_ineq_integer_count")


def _seed_seq_arith_two_terms_sum(rng: random.Random) -> MathSeed:
    a1 = rng.randint(-8, 12)
    d = rng.choice([v for v in range(-4, 7) if v != 0])
    m = rng.randint(2, 5)
    n = m + rng.randint(3, 8)
    k = rng.choice([10, 12, 15, 20, 25])
    am, an = a1 + (m - 1) * d, a1 + (n - 1) * d
    ans = k * (2 * a1 + (k - 1) * d) // 2
    code = (
        f"a1, d = sp.symbols('a1 d')\n"
        f"sol = sp.solve([sp.Eq(a1 + ({m} - 1)*d, {am}), sp.Eq(a1 + ({n} - 1)*d, {an})], [a1, d], dict=True)[0]\n"
        f"ANSWER = sp.Integer({k}) * (2*sol[a1] + ({k} - 1)*sol[d]) / 2"
    )
    desc = (
        f"ลำดับเลขคณิตลำดับหนึ่งมีพจน์ที่ {m} เท่ากับ {am} และพจน์ที่ {n} เท่ากับ {an} "
        f"จงหาผลบวก {k} พจน์แรกของลำดับนี้ (หา a_1 และ d ก่อน; คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("sequences_series", desc, str(ans), code, suggested_stars=3, archetype_id="seq_arith_two_terms_sum")


def _seed_seq_geo_two_terms(rng: random.Random) -> MathSeed:
    b1 = rng.choice([1, 2, 3, 5])
    r = rng.choice([2, 3, -2])
    m = rng.randint(1, 3)
    gap = rng.choice([2, 3]) if r > 0 else 3  # even gap: r^2 = q has two real roots, so say r > 0
    n = m + gap
    t = n + rng.randint(1, 2)
    bm, bn = b1 * r ** (m - 1), b1 * r ** (n - 1)
    ans = b1 * r ** (t - 1)
    code = (
        f"r_ = sp.Symbol('r', real=True)\n"
        f"rs = [v for v in sp.solve(sp.Eq(r_**({n} - {m}), sp.Rational({bn}, {bm})), r_) if v.is_real{' and v > 0' if gap % 2 == 0 else ''}]\n"
        f"assert len(rs) == 1\n"
        f"r = rs[0]\n"
        f"b1 = sp.Integer({bm}) / r**({m} - 1)\n"
        f"ANSWER = b1 * r**({t} - 1)"
    )
    desc = (
        f"ลำดับเรขาคณิตที่มีอัตราส่วนร่วมเป็นจำนวนจริง{'บวก' if gap % 2 == 0 else ''} มีพจน์ที่ {m} เท่ากับ {bm} และพจน์ที่ {n} เท่ากับ {bn} "
        f"จงหาพจน์ที่ {t} (คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("sequences_series", desc, str(ans), code, suggested_stars=3, archetype_id="seq_geo_two_terms")


def _seed_calc_tangent_intercept(rng: random.Random) -> MathSeed:
    a = rng.choice([1, 2])
    b = rng.randint(-4, 4)
    c = rng.randint(-5, 5)
    e = rng.randint(-6, 6)
    x0 = rng.choice([-2, -1, 1, 2, 3])
    x = sp.Symbol("x")
    f = a * x**3 + b * x**2 + c * x + e
    slope = sp.diff(f, x).subs(x, x0)
    y0 = f.subs(x, x0)
    ask = rng.choice(["y_int", "y_int", "x_int"]) if slope != 0 else "y_int"
    ans_val = y0 - slope * x0 if ask == "y_int" else sp.Rational(x0) - sp.Rational(y0, slope)
    ans = _frac_str(sp.Rational(ans_val))
    f_tex = f"{'' if a == 1 else a}x^3{_signed(b, 'x^2')}{_signed(c, 'x')}{_signed(e)}"
    code = (
        f"x = sp.Symbol('x')\n"
        f"f = {a}*x**3 + ({b})*x**2 + ({c})*x + ({e})\n"
        f"m = sp.diff(f, x).subs(x, {x0})\n"
        f"y0 = f.subs(x, {x0})\n"
        + ("ANSWER = y0 - m*(" + str(x0) + ")" if ask == "y_int" else f"assert m != 0\nANSWER = sp.Rational({x0}) - y0 / m")
    )
    ask_th = "จุดตัดแกน Y (ค่า y)" if ask == "y_int" else "จุดตัดแกน X (ค่า x)"
    desc = (
        f"เส้นสัมผัสเส้นโค้ง $y = {f_tex}$ ที่จุด x = {x0} ตัดแกนพิกัดที่จุดหนึ่ง จงหา{ask_th}ของเส้นสัมผัสนี้ "
        f"(หาความชันจากอนุพันธ์แล้วเขียนสมการเส้นตรง; คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("calculus", desc, ans, code, suggested_stars=3, archetype_id="calc_tangent_intercept")


def _seed_real_factor_find_k(rng: random.Random) -> MathSeed:
    r = rng.choice([-3, -2, -1, 1, 2, 3])
    a = rng.randint(-4, 4)
    c = rng.randint(-8, 8)
    rem = rng.choice([0, 0, rng.randint(-6, 8)])
    # P(x) = x^3 + a x^2 + k x + c, P(r) = rem  ->  k = (rem - r^3 - a r^2 - c) / r
    num = rem - r**3 - a * r**2 - c
    if num % r != 0:
        c += num % r  # shift c so k is an integer
        num = rem - r**3 - a * r**2 - c
    k = num // r
    div_tex = f"x{_signed(-r)}"
    cond_th = f"มี {div_tex} เป็นตัวประกอบ" if rem == 0 else f"หารด้วย {div_tex} เหลือเศษ {rem}"
    code = (
        f"k, x = sp.symbols('k x')\n"
        f"P = x**3 + ({a})*x**2 + k*x + ({c})\n"
        f"sol = sp.solve(sp.Eq(P.subs(x, {r}), {rem}), k)\n"
        f"assert len(sol) == 1\n"
        f"ANSWER = sol[0]"
    )
    desc = (
        f"กำหนดพหุนาม $P(x) = x^3{_signed(a, 'x^2')} + kx{_signed(c)}$ ถ้า P(x) {cond_th} "
        f"จงหาค่าของ k (ใช้ทฤษฎีบทเศษเหลือ P({r}) = {rem}; คำตอบแน่นอน = {k}, 3 ดาว)"
    )
    return MathSeed("real_numbers", desc, str(k), code, suggested_stars=3, archetype_id="real_factor_find_k")


def _seed_prob_two_dice(rng: random.Random) -> MathSeed:
    kind = rng.choice(["sum_eq", "sum_ge", "prod_even", "diff_eq"])
    if kind == "sum_eq":
        t = rng.randint(4, 10)
        cond_py, cond_th = f"a + b == {t}", f"ผลบวกของแต้มเท่ากับ {t}"
    elif kind == "sum_ge":
        t = rng.randint(7, 11)
        cond_py, cond_th = f"a + b >= {t}", f"ผลบวกของแต้มอย่างน้อย {t}"
    elif kind == "prod_even":
        t = rng.choice([2, 3])
        cond_py = f"(a * b) % {t} == 0"
        cond_th = "ผลคูณของแต้มเป็นจำนวนคู่" if t == 2 else "ผลคูณของแต้มหารด้วย 3 ลงตัว"
    else:
        t = rng.randint(1, 3)
        cond_py, cond_th = f"abs(a - b) == {t}", f"ผลต่างของแต้มเท่ากับ {t}"
    fav = sum(1 for a in range(1, 7) for b in range(1, 7) if eval(cond_py, {}, {"a": a, "b": b}))
    ans = _frac_str(sp.Rational(fav, 36))
    code = (
        f"S = [(a, b) for a in range(1, 7) for b in range(1, 7)]\n"
        f"fav = [1 for a, b in S if {cond_py}]\n"
        f"ANSWER = sp.Rational(len(fav), len(S))\n"
        f"assert 0 < ANSWER < 1"
    )
    desc = (
        f"ทอดลูกเต๋าที่เที่ยงตรง 2 ลูกพร้อมกัน 1 ครั้ง จงหาความน่าจะเป็นที่{cond_th} "
        f"(แจกแจงปริภูมิตัวอย่าง 36 แบบ; คำตอบแน่นอน = {ans}, 2-3 ดาว)"
    )
    return MathSeed("probability", desc, ans, code, suggested_stars=3, archetype_id="prob_two_dice")


def _seed_mat_3x3_det_param(rng: random.Random) -> MathSeed:
    while True:
        rows = [[rng.randint(-2, 3) for _ in range(3)] for _ in range(3)]
        i, j = rng.randint(0, 2), rng.randint(0, 2)
        x = sp.Symbol("x")
        m = sp.Matrix(rows)
        m[i, j] = x
        det = sp.expand(m.det())
        coef = det.coeff(x, 1)
        if coef != 0:
            break
    x_true = rng.randint(-4, 5)
    target = int(det.subs(x, x_true))
    mat_tex = "\\begin{bmatrix}" + " \\\\ ".join(" & ".join(str(m[r, c]) for c in range(3)) for r in range(3)) + "\\end{bmatrix}"
    code = (
        f"x = sp.Symbol('x')\n"
        f"A = sp.Matrix({[[str(m[r, c]) for c in range(3)] for r in range(3)]}).applyfunc(sp.sympify)\n"
        f"sol = sp.solve(sp.Eq(A.det(), {target}), x)\n"
        f"assert len(sol) == 1\n"
        f"ANSWER = sol[0]"
    )
    desc = (
        f"กำหนด $A = {mat_tex}$ ถ้า det(A) = {target} จงหาค่าของ x "
        f"(กระจายดีเทอร์มิแนนต์ 3x3 ด้วยโคแฟกเตอร์; คำตอบแน่นอน = {x_true}, 3 ดาว)"
    )
    return MathSeed("matrices", desc, str(x_true), code, suggested_stars=3, archetype_id="mat_3x3_det_param")


def _seed_mat_inverse_entry(rng: random.Random) -> MathSeed:
    while True:
        a, b, c, d = (rng.randint(-4, 6) for _ in range(4))
        det = a * d - b * c
        if det in (1, -1, 2, -2, 3, -3, 4, -4, 5, 6):
            break
    k = rng.choice([1, 2, 3])
    ask = rng.choice(["sum_entries", "trace", "det_kAinv"])
    inv = sp.Matrix([[a, b], [c, d]]).inv()
    if ask == "sum_entries":
        val, ask_th, ask_py = sum(inv), "ผลบวกของสมาชิกทุกตัวของ A^(-1)", "sum(A.inv())"
    elif ask == "trace":
        val, ask_th, ask_py = inv.trace(), "ผลบวกของสมาชิกในแนวทแยงหลักของ A^(-1)", "A.inv().trace()"
    else:
        val, ask_th, ask_py = (k * inv).det(), f"det({k}A^(-1))", f"({k} * A.inv()).det()"
    ans = _frac_str(sp.Rational(val))
    code = (
        f"A = sp.Matrix([[{a}, {b}], [{c}, {d}]])\n"
        f"assert A.det() != 0\n"
        f"ANSWER = sp.nsimplify({ask_py})"
    )
    desc = (
        f"กำหนดเมทริกซ์ A = [[{a}, {b}], [{c}, {d}]] (เขียนเป็นเมทริกซ์ 2x2 แถวต่อแถว) จงหา{ask_th} "
        f"(ใช้ A^(-1) = adj(A)/det(A); คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("matrices", desc, ans, code, suggested_stars=3, archetype_id="mat_inverse_2x2")


def _seed_func_domain_int_count(rng: random.Random) -> MathSeed:
    r1 = rng.randint(-5, 2)
    r2 = r1 + rng.randint(4, 9)
    hole = rng.randint(r1 + 1, r2 - 1)
    ints = [x for x in range(r1, r2 + 1) if x != hole]
    ask = rng.choice(["count", "sum"])
    ans = len(ints) if ask == "count" else sum(ints)
    lin = -(r1 + r2)
    const = r1 * r2
    code = (
        f"x = sp.Symbol('x', real=True)\n"
        f"dom = sp.solve_univariate_inequality(-(x**2 + ({lin})*x + ({const})) >= 0, x, relational=False)\n"
        f"dom = dom - sp.FiniteSet({hole})\n"
        f"ints = [k for k in range({r1 - 3}, {r2 + 4}) if k in dom]\n"
        f"ANSWER = sp.Integer({'len(ints)' if ask == 'count' else 'sum(ints)'})"
    )
    desc = (
        f"กำหนด $f(x) = \\frac{{\\sqrt{{-x^2{_signed(-lin, 'x')}{_signed(-const)}}}}}{{x{_signed(-hole)}}}$ "
        f"จงหา{'จำนวนของ' if ask == 'count' else 'ผลบวกของ'}จำนวนเต็มทั้งหมดที่อยู่ในโดเมนของ f "
        f"(ในรากต้องไม่ติดลบ และตัวส่วนห้ามเป็นศูนย์; คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("functions", desc, str(ans), code, suggested_stars=3, archetype_id="func_domain_integer_count")


def _seed_calc_limit_rational(rng: random.Random) -> MathSeed:
    c = rng.choice([v for v in range(-4, 6) if v != 0])
    d = rng.choice([v for v in range(-5, 6) if v not in (c, -c)])
    e = rng.choice([v for v in range(-5, 6) if v not in (c, -c)])
    # lim_{x->c} (x - c)(x - d) / ((x - c)(x - e)) = (c - d)/(c - e)
    val = sp.Rational(c - d, c - e)
    num_lin, num_c = -(c + d), c * d
    den_lin, den_c = -(c + e), c * e
    ans = _frac_str(val)
    code = (
        f"x = sp.Symbol('x')\n"
        f"ANSWER = sp.limit((x**2 + ({num_lin})*x + ({num_c})) / (x**2 + ({den_lin})*x + ({den_c})), x, {c})"
    )
    desc = (
        f"จงหาค่าของ $\\lim_{{x \\to {c}}} \\frac{{x^2{_signed(num_lin, 'x')}{_signed(num_c)}}}{{x^2{_signed(den_lin, 'x')}{_signed(den_c)}}}$ "
        f"(แทนค่าตรงได้ 0/0 ต้องแยกตัวประกอบตัดพจน์ร่วม; คำตอบแน่นอน = {ans}, 2-3 ดาว)"
    )
    return MathSeed("calculus", desc, ans, code, suggested_stars=3, archetype_id="calc_limit_factor_cancel")


def _seed_calc_area_between(rng: random.Random) -> MathSeed:
    kind = rng.choice(["parab_line", "parab_axis"])
    if kind == "parab_line":
        k = rng.choice([3, 6, 9]) if rng.random() < 0.6 else rng.choice([2, 4, 5])
        val = sp.Rational(k**3, 6)
        curve_th = f"เส้นโค้ง $y = x^2$ และเส้นตรง $y = {k}x$"
        code = (
            f"x = sp.Symbol('x', real=True)\n"
            f"pts = sorted(sp.solve(sp.Eq(x**2, {k}*x), x))\n"
            f"ANSWER = sp.integrate({k}*x - x**2, (x, pts[0], pts[1]))"
        )
    else:
        a = rng.randint(-3, 2)
        b = a + rng.choice([3, 6]) if rng.random() < 0.6 else a + rng.choice([2, 4])
        val = sp.Rational((b - a) ** 3, 6)
        lin, const = a + b, -a * b
        curve_th = f"เส้นโค้ง $y = -x^2{_signed(lin, 'x')}{_signed(const)}$ และแกน X"
        code = (
            f"x = sp.Symbol('x', real=True)\n"
            f"f = -x**2 + ({lin})*x + ({const})\n"
            f"pts = sorted(sp.solve(f, x))\n"
            f"ANSWER = sp.integrate(f, (x, pts[0], pts[1]))"
        )
    ans = _frac_str(val)
    desc = (
        f"จงหาพื้นที่ของบริเวณที่ปิดล้อมด้วย{curve_th} (หาจุดตัดก่อนแล้วอินทิเกรต; คำตอบแน่นอน = {ans}, 3-4 ดาว)"
    )
    return MathSeed("calculus", desc, ans, code + "\nassert ANSWER > 0", suggested_stars=4, archetype_id="calc_area_between_curves")


def _seed_prob_normal_count(rng: random.Random) -> MathSeed:
    z = rng.choice(["1", "1.5", "2"])
    side = rng.choice(["above", "below"])
    mu = rng.randint(45, 75)
    sd = rng.choice([4, 5, 6, 8, 10])
    n = rng.choice([500, 1000, 2000, 5000, 10000])
    cut = sp.Rational(mu) + (1 if side == "above" else -1) * sp.Rational(z) * sd
    frac = sp.Rational(1, 2) - sp.Rational(_Z_TABLE[z])
    ans_val = frac * n
    ans = _format_clean_number(float(ans_val), ans_val.q == 1)
    cut_s = _format_clean_number(float(cut), cut.q == 1)
    rel_th = "มากกว่า" if side == "above" else "น้อยกว่า"
    code = (
        f"mu, sd, N = sp.Integer({mu}), sp.Integer({sd}), sp.Integer({n})\n"
        f"zc = abs((sp.Rational('{cut}') - mu) / sd)\n"
        f"assert zc == sp.Rational('{z}')\n"
        f"ANSWER = (sp.Rational(1, 2) - sp.Rational('{_Z_TABLE[z]}')) * N"
    )
    desc = (
        f"ผลสอบของนักเรียน {n} คนมีการแจกแจงปกติ ค่าเฉลี่ย {mu} คะแนน ส่วนเบี่ยงเบนมาตรฐาน {sd} คะแนน "
        f"กำหนด P(0 < Z < {z}) = {_Z_TABLE[z]} จงหาจำนวนนักเรียนที่ได้คะแนน{rel_th} {cut_s} คะแนน "
        f"(แปลงเป็นค่ามาตรฐาน z แล้วใช้สมมาตร; คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("prob_distributions", desc, ans, code, suggested_stars=3, archetype_id="prob_normal_count_tail")


def _seed_count_outfits_restricted(rng: random.Random) -> MathSeed:
    shirts = rng.randint(3, 7)
    pants = rng.randint(2, 5)
    shoes = rng.randint(2, 4)
    bad_s = rng.randint(1, min(2, shirts - 1))
    bad_p = rng.randint(1, min(2, pants - 1))
    ans = shirts * pants * shoes - bad_s * bad_p * shoes
    code = (
        f"total = {shirts} * {pants} * {shoes}\n"
        f"bad = {bad_s} * {bad_p} * {shoes}\n"
        f"ANSWER = sp.Integer(total - bad)\n"
        f"assert ANSWER > 0"
    )
    desc = (
        f"นักเรียนคนหนึ่งมีเสื้อ {shirts} ตัว กางเกง {pants} ตัว และรองเท้า {shoes} คู่ (ทุกชิ้นต่างกัน) "
        f"แต่งตัวโดยเลือกอย่างละ 1 ชิ้น โดยมีเสื้อสีแดง {bad_s} ตัวที่ห้ามใส่คู่กับกางเกงสีเขียว {bad_p} ตัว "
        f"จะแต่งตัวได้ทั้งหมดกี่แบบ (หลักการคูณ ลบกรณีต้องห้าม; คำตอบแน่นอน = {ans}, 2-3 ดาว)"
    )
    return MathSeed("counting", desc, str(ans), code, suggested_stars=3, archetype_id="count_outfits_restricted")


def _seed_sets_two_set_word(rng: random.Random) -> MathSeed:
    both = rng.randint(3, 15)
    only_a = rng.randint(5, 25)
    only_b = rng.randint(5, 25)
    neither = rng.randint(0, 12)
    n_a, n_b = only_a + both, only_b + both
    total = only_a + only_b + both + neither
    ask = rng.choice(["both", "only_a", "exactly_one"])
    ans = {"both": both, "only_a": only_a, "exactly_one": only_a + only_b}[ask]
    ask_th = {"both": "ชอบทั้งสองวิชา", "only_a": "ชอบคณิตศาสตร์เพียงวิชาเดียว", "exactly_one": "ชอบเพียงวิชาเดียวเท่านั้น"}[ask]
    code = (
        f"U, nA, nB, neither = {total}, {n_a}, {n_b}, {neither}\n"
        f"n_union = U - neither\n"
        f"n_both = nA + nB - n_union\n"
        f"assert 0 <= n_both <= min(nA, nB)\n"
        f"vals = {{'both': n_both, 'only_a': nA - n_both, 'exactly_one': n_union - n_both}}\n"
        f"ANSWER = sp.Integer(vals['{ask}'])"
    )
    desc = (
        f"สำรวจนักเรียน {total} คน พบว่าชอบคณิตศาสตร์ {n_a} คน ชอบฟิสิกส์ {n_b} คน และไม่ชอบทั้งสองวิชา {neither} คน "
        f"จงหาจำนวนนักเรียนที่{ask_th} (ใช้ n(A ∪ B) = n(A) + n(B) - n(A ∩ B); คำตอบแน่นอน = {ans}, 2 ดาว)"
    )
    return MathSeed("sets", desc, str(ans), code, suggested_stars=2, archetype_id="sets_two_set_word")


_SEEDERS = {
    "sets": _seed_sets,
    "logic": _seed_logic,
    "real_numbers": _seed_real_numbers,
    "functions": _seed_functions,
    "expo_log": _seed_expo_log,
    "trigonometry": _seed_trigonometry,
    "complex_numbers": _seed_complex_numbers,
    "matrices": _seed_matrices,
    "sequences_series": _seed_sequences_series,
    "analytic_geometry": _seed_analytic_geometry,
    "vectors_3d": _seed_vectors_3d,
    "statistics": _seed_statistics,
    "prob_distributions": _seed_prob_distributions,
    "counting": _seed_counting,
    "probability": _seed_probability,
    "calculus": _seed_calculus,
}


@dataclass(frozen=True)
class SeedArchetype:
    """One seed archetype and the syllabus sub-skill(s) it genuinely tests."""

    archetype_id: str
    chapter_id: str
    sub_skills: tuple[str, ...]
    build: Callable[[random.Random], MathSeed]


def _forced(fn: Callable[..., MathSeed], archetype_id: str, siblings: tuple[str, ...]) -> Callable[[random.Random], MathSeed]:
    """Make a multi-archetype chapter seeder return exactly one archetype (by excluding its siblings)."""
    others = set(siblings) - {archetype_id}

    def build(rng: random.Random) -> MathSeed:
        return fn(rng, exclude=others)

    return build


# Older chapter seeders that hold several archetypes: archetype_id -> sub-skills it fits.
_CHAPTER_SEEDER_MAP: dict[str, tuple[Callable[..., MathSeed], dict[str, tuple[str, ...]]]] = {
    "sets": (_seed_sets, {"sets_three_venn_none": ("cardinality_word_problem", "set_operations_venn")}),
    "logic": (_seed_logic, {
        "logic_truth_count": ("truth_table_equivalence",),
        "logic_false_implication": ("truth_table_equivalence",),
    }),
    "real_numbers": (_seed_real_numbers, {
        "real_quad_ineq_int_sum": ("rational_inequalities",),
        "real_poly_remainder_sum": ("polynomial_remainder_factor",),
    }),
    "functions": (_seed_functions, {
        "func_quad_closed_range": ("domain_range_graph",),
        "func_composite_inverse": ("composite_inverse_function",),
    }),
    "expo_log": (_seed_expo_log, {
        "expo_log_domain_quad": ("log_equations_inequalities",),
        "expo_sub_roots_sum": ("expo_equations_inequalities",),
    }),
    "trigonometry": (_seed_trigonometry, {
        "trig_arctan_sum": ("inverse_trig_functions",),
        "trig_double_angle": ("trig_identities_equations",),
        "trig_law_of_cosines": ("law_of_sines_cosines_applied",),
    }),
    "complex_numbers": (_seed_complex_numbers, {
        "complex_modulus_prod": ("complex_algebra_conjugate_modulus",),
        "complex_conjugate_poly": ("complex_polynomial_roots",),
    }),
    "matrices": (_seed_matrices, {
        "mat_det_power": ("determinant_inverse_adjoint",),
        "mat_2x2_linear_system": ("linear_systems_cramer_row_ops",),
    }),
    "sequences_series": (_seed_sequences_series, {
        "seq_arith_geo_mixed_n": ("arithmetic_geometric_sequences",),
        "seq_infinite_geometric_sum": ("infinite_series_limit_convergence",),
    }),
    "analytic_geometry": (_seed_analytic_geometry, {
        "conic_ellipse_focal_perimeter": ("parabola_ellipse_hyperbola",),
        "conic_hyperbola_focal_axis": ("parabola_ellipse_hyperbola",),
    }),
    "vectors_3d": (_seed_vectors_3d, {
        "vec_parallelepiped_volume": ("cross_product_area_volume",),
        "vec_parallelogram_area_sq": ("cross_product_area_volume",),
    }),
    "statistics": (_seed_statistics, {
        "stat_sorted_mean": ("central_tendency_mean_median_mode",),
        "stat_weighted_mean": ("central_tendency_mean_median_mode",),
    }),
    "prob_distributions": (_seed_prob_distributions, {
        "prob_dist_binomial_ev_var": ("binomial_distribution",),
        "prob_dist_discrete_pmf": ("discrete_random_variable_expected_value",),
    }),
    "counting": (_seed_counting, {
        "count_committee": ("combinations_binomial_theorem",),
        "count_binomial_coeff": ("combinations_binomial_theorem",),
    }),
    "probability": (_seed_probability, {"prob_two_red_balls": ("classical_probability_sample_space",)}),
    "calculus": (_seed_calculus, {
        "calc_tangent_slope": ("differentiation_tangent_rate",),
        "calc_definite_area": ("integration_area_under_curve",),
        "calc_limit_cont": ("limit_continuity",),
    }),
}

# Single-archetype seeders added so each sub-skill has a seed that fits it.
_SINGLE_ARCHETYPES: tuple[tuple[Callable[[random.Random], MathSeed], str, str, tuple[str, ...]], ...] = (
    (_seed_sets_power_set_diff, "sets_power_set_diff", "sets", ("power_set_subset",)),
    (_seed_logic_tautology_count, "logic_tautology_count", "logic", ("tautology_validity",)),
    (_seed_logic_quantifier_count, "logic_quantifier_count", "logic", ("quantifiers_negation",)),
    (_seed_real_abs_sum_count, "real_abs_sum_count", "real_numbers", ("absolute_value_equations_inequalities",)),
    (_seed_func_piecewise_tariff, "func_piecewise_tariff", "functions", ("piecewise_applied_function",)),
    (_seed_expo_doubling_time, "expo_doubling_time", "expo_log", ("expo_log_growth_decay_model",)),
    (_seed_complex_demoivre_power, "complex_demoivre_power", "complex_numbers", ("polar_form_demoivre_roots",)),
    (_seed_complex_nth_roots_quadrant, "complex_nth_roots_quadrant", "complex_numbers", ("polar_form_demoivre_roots",)),
    (_seed_mat_transpose_trace, "mat_transpose_trace", "matrices", ("matrix_operations_transpose",)),
    (_seed_seq_telescoping_sum, "seq_telescoping_sum", "sequences_series", ("sigma_telescoping_series",)),
    (_seed_seq_sigma_poly, "seq_sigma_poly", "sequences_series", ("sigma_telescoping_series",)),
    (_seed_seq_annuity, "seq_annuity_future_value", "sequences_series", ("financial_math_compound_annuity",)),
    (_seed_geo_point_line_distance, "geo_point_line_distance", "analytic_geometry", ("line_distance_slope",)),
    (_seed_geo_circle_center_radius, "geo_circle_center_radius", "analytic_geometry", ("circle_equations",)),
    (_seed_vec_linear_combo_norm, "vec_linear_combo_norm_sq", "vectors_3d", ("vector_addition_scalar_3d",)),
    (_seed_vec_dot_from_norms, "vec_dot_from_norms", "vectors_3d", ("dot_product_angle_projection",)),
    (_seed_vec_scalar_projection, "vec_scalar_projection", "vectors_3d", ("dot_product_angle_projection",)),
    (_seed_stat_quartile_sum, "stat_quartile_sum", "statistics", ("position_percentile_quartile_boxplot",)),
    (_seed_stat_variance, "stat_population_variance", "statistics", ("dispersion_sd_variance_iqr",)),
    (_seed_stat_linear_transform, "stat_linear_transform", "statistics", ("data_transformation_linear_scaling",)),
    (_seed_prob_normal_percent, "prob_normal_percent_between", "prob_distributions", ("normal_distribution_z_score",)),
    (_seed_count_digit_numbers, "count_digit_numbers", "counting", ("fundamental_counting_principle",)),
    (_seed_count_circular_together, "count_circular_together", "counting", ("permutations_linear_circular",)),
    (_seed_count_word_arrangements, "count_word_arrangements", "counting", ("permutations_linear_circular",)),
    (_seed_prob_divisible_or, "prob_divisible_or", "probability", ("complementary_addition_rules",)),
    (_seed_prob_conditional_table, "prob_conditional_table", "probability", ("conditional_probability_independence",)),
    (_seed_calc_open_box_max, "calc_open_box_max", "calculus", ("extrema_optimization_word_problem",)),
    # Added 2026-12-13: more question shapes for high-weight sub-skills (see question-diversity notes in README).
    (_seed_complex_conj_equation, "complex_conj_equation", "complex_numbers", ("complex_algebra_conjugate_modulus",)),
    (_seed_complex_division, "complex_division_re_im", "complex_numbers", ("complex_algebra_conjugate_modulus",)),
    (_seed_trig_eq_count, "trig_quadratic_eq_count", "trigonometry", ("trig_identities_equations",)),
    (_seed_log_ineq_int, "log_ineq_integer_count", "expo_log", ("log_equations_inequalities",)),
    (_seed_expo_ineq_int, "expo_ineq_integer_count", "expo_log", ("expo_equations_inequalities",)),
    (_seed_seq_arith_two_terms_sum, "seq_arith_two_terms_sum", "sequences_series", ("arithmetic_geometric_sequences",)),
    (_seed_seq_geo_two_terms, "seq_geo_two_terms", "sequences_series", ("arithmetic_geometric_sequences",)),
    (_seed_calc_tangent_intercept, "calc_tangent_intercept", "calculus", ("differentiation_tangent_rate",)),
    (_seed_real_factor_find_k, "real_factor_find_k", "real_numbers", ("polynomial_remainder_factor",)),
    (_seed_prob_two_dice, "prob_two_dice", "probability", ("classical_probability_sample_space",)),
    (_seed_mat_3x3_det_param, "mat_3x3_det_param", "matrices", ("determinant_inverse_adjoint",)),
    (_seed_mat_inverse_entry, "mat_inverse_2x2", "matrices", ("determinant_inverse_adjoint",)),
    (_seed_func_domain_int_count, "func_domain_integer_count", "functions", ("domain_range_graph",)),
    (_seed_calc_limit_rational, "calc_limit_factor_cancel", "calculus", ("limit_continuity",)),
    (_seed_calc_area_between, "calc_area_between_curves", "calculus", ("integration_area_under_curve",)),
    (_seed_prob_normal_count, "prob_normal_count_tail", "prob_distributions", ("normal_distribution_z_score",)),
    (_seed_count_outfits_restricted, "count_outfits_restricted", "counting", ("fundamental_counting_principle",)),
    (_seed_sets_two_set_word, "sets_two_set_word", "sets", ("cardinality_word_problem",)),
)


def _build_registry() -> dict[str, SeedArchetype]:
    reg: dict[str, SeedArchetype] = {}
    for chapter_id, (fn, arch_map) in _CHAPTER_SEEDER_MAP.items():
        siblings = tuple(arch_map)
        for aid, skills in arch_map.items():
            reg[aid] = SeedArchetype(aid, chapter_id, skills, _forced(fn, aid, siblings))
    for fn, aid, chapter_id, skills in _SINGLE_ARCHETYPES:
        assert aid not in reg, aid
        reg[aid] = SeedArchetype(aid, chapter_id, skills, fn)
    return reg


ARCHETYPES: dict[str, SeedArchetype] = _build_registry()


def archetypes_for(chapter_id: str, sub_skill_id: str | None = None) -> list[SeedArchetype]:
    """Archetypes of a chapter; with ``sub_skill_id``, only those declared to fit that sub-skill."""
    return [
        a
        for a in ARCHETYPES.values()
        if a.chapter_id == chapter_id and (sub_skill_id is None or sub_skill_id in a.sub_skills)
    ]


def seed_coverage(subskill_probs: dict[str, float] | None = None) -> list[dict]:
    """One row per syllabus sub-skill: how many seed archetypes fit it, which ones, and its blueprint weight."""
    from src.schema import load_syllabus

    rows: list[dict] = []
    for strand in load_syllabus().strands:
        for ch in strand.chapters:
            for sk in ch.sub_skills:
                archs = [a.archetype_id for a in archetypes_for(ch.id, sk)]
                rows.append(
                    {
                        "sub_skill_id": sk,
                        "chapter_id": ch.id,
                        "n_archetypes": len(archs),
                        "archetypes": ", ".join(archs),
                        "blueprint_weight": round((subskill_probs or {}).get(sk, 0.0), 5),
                    }
                )
    rows.sort(key=lambda r: (-r["blueprint_weight"], r["chapter_id"], r["sub_skill_id"]))
    return rows


def escalate_seed_for_level(base: MathSeed, difficulty_level: int, rng: random.Random) -> MathSeed:
    """Deterministically chain diverse cross-chapter Stage-2 / Stage-3 SymPy transforms for Level 2 & 3.

    Uses 4 distinct natural IPST-style cross-chapter bridges (arithmetic series sum, quadratic Vieta roots,
    function evaluation, and direct/scaled transform) so exams NEVER look copy-pasted with one wrapper formula.
    """
    if difficulty_level <= 1:
        return base
    try:
        base_expr = sp.sympify(base.exact_answer)
        base_val = float(sp.N(base_expr))
    except Exception:
        return base

    if not (abs(base_val) <= 200 and abs(base_val * 10 - round(base_val * 10)) < 1e-6):
        return base

    is_int = bool(base_expr.is_integer)
    # Use neutral symbol 'M' (NEVER 'k', which collides with parameter k in piecewise functions!)
    k_ref = "M" if base_val >= 0 else "|M|"
    k_sympy = "_m1" if base_val >= 0 else "sp.Abs(_m1)"
    k_num = base_expr if base_val >= 0 else sp.Abs(base_expr)
    stars = 4 if difficulty_level == 2 else 5
    lvl_tag = "Level 2 (+50%)" if difficulty_level == 2 else "Level 3 (PAT1-Elite)"

    # Choose among 4 distinct natural cross-chapter bridges (no repetitive m = |k| + c pattern!)
    bridges = ["series_sum", "vieta_roots", "func_eval", "linear_combo"]
    rng.shuffle(bridges)

    for bridge in bridges:
        if bridge == "series_sum" and is_int and abs(base_val) <= 60:
            # Cross-chapter bridge: Arithmetic series S_n with a_1 = M (or |M|) and common diff d
            n_terms = rng.choice([4, 5, 6] if difficulty_level == 2 else [6, 8, 10])
            d_step = rng.randint(2, 5 if difficulty_level == 2 else 9)
            val_expr = sp.simplify(sp.Rational(n_terms, 2) * (2 * k_num + (n_terms - 1) * d_step))
            val_f = float(sp.N(val_expr))
            if val_expr.is_integer and 0 <= val_f <= 9000:
                ans_str = str(int(val_expr))
                code = (
                    f"{base.sympy_code}\n"
                    f"_m1 = ANSWER\n"
                    f"ANSWER = sp.simplify(sp.Rational({n_terms}, 2) * (2*({k_sympy}) + ({n_terms} - 1)*{d_step}))\n"
                    f"assert ANSWER >= 0"
                )
                desc = (
                    f"[{lvl_tag} — บูรณาการข้ามบทกับอนุกรมเลขคณิต (ห้ามเขียนคำว่า 'ขั้นที่ 1/2' ในตัวโจทย์)]\n"
                    f"  เงื่อนไขหลัก (ให้ M แทนคำตอบของเงื่อนไขนี้ทั้งหมด): {base.params_description_th}\n"
                    f"  เงื่อนไขเชื่อมโยง: กำหนดลำดับเลขคณิตมีพจน์แรกเท่ากับ ${k_ref}$ และผลต่างร่วม $d = {d_step}$ "
                    f"จงหาผลบวก {n_terms} พจน์แรกของลำดับเลขคณิตนี้ (คำตอบสุดท้ายแน่นอน = {ans_str}, {stars} ดาว)"
                )
                return MathSeed(base.chapter_id, desc, ans_str, code, suggested_stars=stars, archetype_id=base.archetype_id)

        if bridge == "vieta_roots" and is_int and abs(base_val) <= 30:
            p_add = rng.randint(2, 6 if difficulty_level == 2 else 11)
            q_prod = rng.randint(3, 9)
            val_expr = sp.simplify((k_num + p_add) ** 2 - 2 * q_prod)
            val_f = float(sp.N(val_expr))
            disc = float(sp.N((k_num + p_add) ** 2 - 4 * q_prod))
            if disc > 0 and 0 <= val_f <= 9000:
                ans_str = str(int(val_expr))
                code = (
                    f"{base.sympy_code}\n"
                    f"_m1 = ANSWER\n"
                    f"_s = ({k_sympy}) + {p_add}\n"
                    f"assert _s**2 - 4*{q_prod} > 0\n"
                    f"ANSWER = sp.simplify(_s**2 - 2*{q_prod})\n"
                    f"assert ANSWER >= 0"
                )
                desc = (
                    f"[{lvl_tag} — บูรณาการข้ามบทกับพหุนามและรากสมการกำลังสอง (ห้ามเขียนคำว่า 'ขั้นที่ 1/2' ในตัวโจทย์)]\n"
                    f"  เงื่อนไขหลัก (ให้ M แทนคำตอบของเงื่อนไขนี้ทั้งหมด): {base.params_description_th}\n"
                    f"  เงื่อนไขเชื่อมโยง: ถ้า $r_1, r_2$ เป็นคำตอบของสมการ $t^2 - ({k_ref} + {p_add})t + {q_prod} = 0$ "
                    f"จงหาค่าของ $r_1^2 + r_2^2$ (คำตอบสุดท้ายแน่นอน = {ans_str}, {stars} ดาว)"
                )
                return MathSeed(base.chapter_id, desc, ans_str, code, suggested_stars=stars, archetype_id=base.archetype_id)

        if bridge == "func_eval" and is_int and abs(base_val) <= 35:
            a_c = rng.choice([2, 3])
            b_c = rng.randint(1, 5)
            c_c = rng.randint(4, 15)
            val_expr = sp.simplify(a_c * (k_num**2) + b_c * k_num + c_c)
            val_f = float(sp.N(val_expr))
            if 0 <= val_f <= 9000:
                ans_str = str(int(val_expr))
                code = (
                    f"{base.sympy_code}\n"
                    f"_m1 = ANSWER\n"
                    f"_mv = {k_sympy}\n"
                    f"ANSWER = sp.simplify({a_c}*(_mv**2) + {b_c}*_mv + {c_c})\n"
                    f"assert ANSWER >= 0"
                )
                desc = (
                    f"[{lvl_tag} — บูรณาการข้ามบทกับฟังก์ชัน (ห้ามเขียนคำว่า 'ขั้นที่ 1/2' ในตัวโจทย์)]\n"
                    f"  เงื่อนไขหลัก (ให้ M แทนคำตอบของเงื่อนไขนี้ทั้งหมด): {base.params_description_th}\n"
                    f"  เงื่อนไขเชื่อมโยง: กำหนดฟังก์ชัน $g(x) = {a_c}x^2 + {b_c}x + {c_c}$ "
                    f"จงหาค่าของ $g({k_ref})$ (คำตอบสุดท้ายแน่นอน = {ans_str}, {stars} ดาว)"
                )
                return MathSeed(base.chapter_id, desc, ans_str, code, suggested_stars=stars, archetype_id=base.archetype_id)

        if bridge == "linear_combo":
            m_coef = rng.choice([2, 3, 4] if difficulty_level == 2 else [3, 4, 5])
            c_add = rng.randint(5, 25 if difficulty_level == 2 else 45)
            val_expr = sp.simplify(m_coef * k_num + c_add)
            val_f = float(sp.N(val_expr))
            if 0 <= val_f <= 9999.99 and abs(val_f * 100 - round(val_f * 100)) < 1e-4:
                ans_str = str(int(val_expr)) if val_expr.is_integer else f"{val_f:.2f}".rstrip("0").rstrip(".")
                code = (
                    f"{base.sympy_code}\n"
                    f"_m1 = ANSWER\n"
                    f"ANSWER = sp.simplify({m_coef}*({k_sympy}) + {c_add})\n"
                    f"assert ANSWER >= 0"
                )
                desc = (
                    f"[{lvl_tag} — เชื่อมโยงเงื่อนไขต่อยอด (ห้ามเขียนคำว่า 'ขั้นที่ 1/2' ในตัวโจทย์)]\n"
                    f"  เงื่อนไขหลัก (ให้ M แทนคำตอบของเงื่อนไขนี้ทั้งหมด): {base.params_description_th}\n"
                    f"  เป้าหมายปลายทาง: จงหาค่าของ ${m_coef}{k_ref} + {c_add}$ "
                    f"(คำตอบสุดท้ายแน่นอน = {ans_str}, {stars} ดาว)"
                )
                return MathSeed(base.chapter_id, desc, ans_str, code, suggested_stars=stars, archetype_id=base.archetype_id)

    return base


def generate_verified_seed(
    chapter_id: str,
    seed: int | None = None,
    difficulty_level: int = 1,
    exclude_archetypes: set[str] | None = None,
    sub_skill_id: str | None = None,
    memory=None,
    param_tries: int = 8,
) -> MathSeed | None:
    """Return a SymPy-preverified parameter seed for a chapter, or for one sub-skill of it.

    With ``memory`` (a ``seed_memory.SeedUsageMemory``), the archetype used longest ago (across runs) is
    preferred, and up to ``param_tries`` number sets are drawn to find one that has not been used before.

    With ``sub_skill_id``, only archetypes declared for that sub-skill are used. If none fits, this returns
    None instead of borrowing an unrelated archetype from the same chapter (the LLM then writes the question
    without a seed, and the item goes through the normal logic audit).
    """
    candidates = archetypes_for(chapter_id, sub_skill_id)
    if not candidates:
        return None
    excl = exclude_archetypes or set()
    rng = random.Random(seed)
    fresh = [a for a in candidates if a.archetype_id not in excl] or candidates
    if memory is None:
        pick = rng.choice(fresh)
        base = pick.build(rng)
    else:
        from src.seed_memory import params_fingerprint

        pick = memory.pick_archetype(fresh, rng)
        base, best_t = None, None
        for _ in range(max(1, param_tries)):
            cand = pick.build(rng)
            t = memory.params_last_used(params_fingerprint(cand.archetype_id, cand.params_description_th))
            if best_t is None or t < best_t:
                base, best_t = cand, t
            if t == 0:
                break
        memory.record(base.archetype_id, base.params_description_th)
    if base.archetype_id != pick.archetype_id:  # pragma: no cover - registry/seeder mismatch
        raise RuntimeError(f"Seeder for {pick.archetype_id} returned {base.archetype_id!r}")
    return escalate_seed_for_level(base, difficulty_level=difficulty_level, rng=rng)


_NON_NEGATIVE_CHAPTERS = {"sets", "logic", "counting", "probability", "prob_distributions"}


def _format_clean_number(val: float, is_int: bool) -> str:
    if is_int or abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.4f}".rstrip("0").rstrip(".")


def build_deterministic_mcq_choices(
    exact_answer: str,
    chapter_id: str,
    rng: random.Random | None = None,
) -> tuple[list[str], str]:
    """Deterministically build 5 mathematically distinct MCQ choices and exact 1-based answer index.

    Guarantees 100% alignment between `sympy_code` / `exact_answer`, `choices_latex`, and `answer`.
    """
    r = rng or random.Random()
    if chapter_id == "logic":
        ans_int = int(round(float(sp.N(sp.sympify(exact_answer)))))
        if 0 <= ans_int <= 4:
            return ["0", "1", "2", "3", "4"], str(ans_int + 1)

    ans_val = float(sp.N(sp.sympify(exact_answer)))
    is_int = abs(ans_val - round(ans_val)) < 1e-9
    non_neg = chapter_id in _NON_NEGATIVE_CHAPTERS
    is_prob = chapter_id in {"probability", "prob_distributions"} and 0.0 <= ans_val <= 1.0

    distractors: list[float] = []
    seen = [ans_val]

    def _try_add(cand: float) -> None:
        if not math.isfinite(cand):
            return
        if is_prob and not (0.0 < cand < 1.0):
            return
        if non_neg and cand < 0:
            return
        if any(math.isclose(cand, s, rel_tol=1e-4, abs_tol=1e-4) for s in seen):
            return
        seen.append(cand)
        distractors.append(cand)

    if is_prob:
        offsets = [-0.2, -0.1, -0.05, 0.05, 0.1, 0.15, 0.2, 0.25, -0.15, 0.3]
        r.shuffle(offsets)
        for off in offsets:
            _try_add(round(ans_val + off, 4))
            if len(distractors) == 4:
                break
        step = 0.02
        while len(distractors) < 4:
            _try_add(round(min(0.98, max(0.02, ans_val + step)), 4))
            step = -step if step > 0 else abs(step) + 0.03
    elif is_int:
        ans_i = int(round(ans_val))
        mag = max(1, abs(ans_i))
        step = 1 if mag < 20 else (2 if mag < 60 else (5 if mag < 200 else max(10, round(mag * 0.05 / 5) * 5)))
        # Uniform random target position 0..4 (eliminates Choice-3 bias while keeping choices sorted ascending!)
        max_below = 4 if (not non_neg or ans_i >= 4 * step) else max(0, int(ans_i // step))
        target_pos = r.randint(0, min(4, max_below))
        for k_below in range(1, target_pos + 1):
            _try_add(float(ans_i - k_below * step))
        for k_above in range(1, (4 - target_pos) + 1):
            _try_add(float(ans_i + k_above * step))
        extra = 5
        while len(distractors) < 4:
            _try_add(float(ans_i + extra * step))
            extra += 1
            if len(distractors) == 4:
                break
        k = 1
        while len(distractors) < 4:
            _try_add(float(ans_i + k * step))
            k += 1
    else:
        step = 0.5 if abs(ans_val) < 10 else max(1.0, round(abs(ans_val) * 0.1, 1))
        raw_cands = [
            ans_val - 2 * step,
            ans_val - step,
            ans_val + step,
            ans_val + 2 * step,
            -ans_val,
            ans_val + 3 * step,
        ]
        r.shuffle(raw_cands)
        for c in raw_cands:
            _try_add(round(c, 4))
            if len(distractors) == 4:
                break
        k = 1
        while len(distractors) < 4:
            _try_add(round(ans_val + k * step, 4))
            k += 1

    # Keep exact_answer string verbatim for the true choice, format distractors cleanly
    pairs = [(ans_val, exact_answer.strip())] + [
        (d, _format_clean_number(d, is_int)) for d in distractors[:4]
    ]
    pairs.sort(key=lambda p: p[0])
    choices = [p[1] for p in pairs]
    correct_idx = next(
        idx for idx, (v, _) in enumerate(pairs, start=1)
        if math.isclose(v, ans_val, rel_tol=1e-4, abs_tol=1e-4)
    )
    return choices, str(correct_idx)


def verify_seed_numbers_in_stem(seed_obj: MathSeed, stem_latex: str) -> tuple[bool, str | None]:
    """Ensure the LLM did not alter the core numerical parameters from `seed_obj` in `stem_latex`."""
    # Strip the trailing "(คำตอบแน่นอน = ...)" / "(ใช้ตัวเลือก ...)" hint before extracting premise numbers
    premise = re.split(r"\(คำตอบแน่นอน|\(ใช้ตัวเลือก", seed_obj.params_description_th)[0]
    raw_nums = re.findall(r"(?<![A-Za-z_])(\d+(?:\.\d+)?)", premise)
    # Deduplicate while preserving order; ignore tiny structural counts like "3 อย่าง", "4 ข้อ"
    distinct_nums: list[str] = []
    for n in raw_nums:
        if n not in distinct_nums:
            distinct_nums.append(n)
    if not distinct_nums:
        return True, None

    norm_stem = stem_latex.replace(",", "").replace("{", "").replace("}", "").replace("$", "")
    missing: list[str] = []
    large_missing: list[str] = []
    for n in distinct_nums:
        if n not in norm_stem:
            missing.append(n)
            try:
                if float(n) >= 10:
                    large_missing.append(n)
            except ValueError:
                pass

    if large_missing:
        return (
            False,
            f"Stem omitted/altered seed parameter(s): {', '.join(large_missing[:4])}",
        )
    hit_ratio = (len(distinct_nums) - len(missing)) / len(distinct_nums)
    if hit_ratio < 0.70:
        return (
            False,
            f"Stem diverged from seed numbers (missing: {', '.join(missing[:4])})",
        )
    return True, None

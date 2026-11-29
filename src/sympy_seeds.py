"""SymPy-First deterministic parameter generators covering ALL 16 Syllabus 2560 chapters.

Guarantees mathematically consistent, solvable parameters and realistic difficulty calibration
BEFORE the LLM writes the Thai word problem.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass

import sympy as sp


@dataclass(frozen=True)
class MathSeed:
    chapter_id: str
    params_description_th: str
    exact_answer: str
    sympy_code: str
    suggested_stars: int = 3
    archetype_id: str = ""


def _seed_sets(rng: random.Random) -> MathSeed:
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
    return MathSeed("sets", desc, str(ans), code, suggested_stars=3)


def _seed_logic(rng: random.Random, exclude: set[str] | None = None) -> MathSeed:
    excl = exclude or set()
    opts = [a for a in ("logic_truth_count", "logic_false_implication") if a not in excl] or [
        "logic_truth_count",
        "logic_false_implication",
    ]
    pick = rng.choice(opts)
    if pick == "logic_truth_count":
        p_val = rng.choice([True, False])
        q_val = rng.choice([True, False])
        r_val = rng.choice([True, False])

        stmt1 = (not p_val) or q_val                 # p -> q
        stmt2 = (p_val and (not r_val))              # p ^ ~r
        stmt3 = (q_val == r_val)                     # q <-> r
        stmt4 = (not (p_val or q_val)) or r_val      # (p v q) -> r
        ans = sum([stmt1, stmt2, stmt3, stmt4])

        p_th = "จริง" if p_val else "เท็จ"
        q_th = "จริง" if q_val else "เท็จ"
        r_th = "จริง" if r_val else "เท็จ"
        code = (
            f"p, q, r = {p_val}, {q_val}, {r_val}\n"
            f"stmts = [(not p) or q, p and (not r), q == r, (not (p or q)) or r]\n"
            f"ANSWER = sp.Integer(sum(1 for s in stmts if s))\n"
            f"assert 0 <= ANSWER <= 4"
        )
        desc = (
            f"กำหนดให้ประพจน์ $p, q, r$ มีค่าความจริงเป็น {p_th}, {q_th}, {r_th} ตามลำดับ "
            f"พิจารณาข้อความ 4 ข้อต่อไปนี้: (ก) $p \\rightarrow q$, (ข) $p \\land \\sim r$, "
            f"(ค) $q \\leftrightarrow r$, (ง) $(p \\lor q) \\rightarrow r$ "
            f"-> ถามว่ามีข้อความที่มีค่าความจริงเป็น “จริง” กี่ข้อ (ใช้ตัวเลือก 0, 1, 2, 3, 4 เท่านั้น; คำตอบแน่นอน = {ans})"
        )
        return MathSeed("logic", desc, str(ans), code, suggested_stars=3, archetype_id=pick)

    # Archetype 2: Deduce truth values from a compound false implication (p ^ ~q) -> (r v s) == F
    p_v, q_v, r_v, s_v = True, False, False, False
    flip = rng.choice([True, False])
    stmts_expr = (
        "[(not p) or r, q == s, (p and (not q)) == (not r), (r or q) or (not s)]"
        if flip
        else "[p and s, (not q) or r, q == r, (p or r) and (not s)]"
    )
    stmts_th = (
        "(ก) $\\sim p \\lor r$, (ข) $q \\leftrightarrow s$, (ค) $(p \\land \\sim q) \\leftrightarrow \\sim r$, (ง) $(r \\lor q) \\lor \\sim s$"
        if flip
        else "(ก) $p \\land s$, (ข) $\\sim q \\lor r$, (ค) $q \\leftrightarrow r$, (ง) $(p \\lor r) \\land \\sim s$"
    )
    vals = (
        [(not p_v) or r_v, q_v == s_v, (p_v and (not q_v)) == (not r_v), (r_v or q_v) or (not s_v)]
        if flip
        else [p_v and s_v, (not q_v) or r_v, q_v == r_v, (p_v or r_v) and (not s_v)]
    )
    ans = sum(1 for v in vals if v)
    code = (
        f"p, q, r, s = True, False, False, False\n"
        f"assert not ((not (p and (not q))) or (r or s))\n"
        f"stmts = {stmts_expr}\n"
        f"ANSWER = sp.Integer(sum(1 for x in stmts if x))\n"
        f"assert 0 <= ANSWER <= 4"
    )
    desc = (
        f"กำหนดให้ประพจน์ $(p \\land \\sim q) \\rightarrow (r \\lor s)$ มีค่าความจริงเป็นเท็จ "
        f"พิจารณาข้อความ 4 ข้อต่อไปนี้: {stmts_th} "
        f"-> ถามว่ามีข้อความที่มีค่าความจริงเป็น “จริง” กี่ข้อ (ใช้ตัวเลือก 0, 1, 2, 3, 4 เท่านั้น; คำตอบแน่นอน = {ans}, 3-4 ดาว)"
    )
    return MathSeed("logic", desc, str(ans), code, suggested_stars=4, archetype_id=pick)


def _seed_real_numbers(rng: random.Random, exclude: set[str] | None = None) -> MathSeed:
    excl = exclude or set()
    opts = [a for a in ("real_quad_ineq_int_sum", "real_poly_remainder_sum") if a not in excl] or [
        "real_quad_ineq_int_sum",
        "real_poly_remainder_sum",
    ]
    pick = rng.choice(opts)
    if pick == "real_quad_ineq_int_sum":
        r1 = rng.randint(-3, 1)
        r2 = r1 + rng.randint(3, 6)
        ints = list(range(r1, r2 + 1))
        ans = sum(ints)
        b_coef = -(r1 + r2)
        c_coef = r1 * r2
        code = (
            f"ints = [k for k in range({r1 - 2}, {r2 + 3}) if (k - ({r1}))*(k - ({r2})) <= 0]\n"
            f"assert len(ints) > 0\n"
            f"ANSWER = sp.Integer(sum(ints))"
        )
        desc = (
            f"จงหาผลบวกของจำนวนเต็ม x ทั้งหมดที่สอดคล้องอสมการ x^2 + ({b_coef})x + ({c_coef}) <= 0 "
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
    p1 = rng.randint(1, 3)
    p2 = p1 + rng.randint(1, 3)
    u, v = 2**p1, 2**p2
    ans = p1 + p2
    code = (
        f"t = sp.Symbol('t', positive=True)\n"
        f"ts = sp.solve(sp.Eq(t**2 - {u + v}*t + {u * v}, 0), t)\n"
        f"xs = [sp.log(val, 2) for val in ts]\n"
        f"assert len(xs) == 2\n"
        f"ANSWER = sum(xs)"
    )
    desc = (
        f"จงหาผลบวกของคำตอบจำนวนจริง x ทั้งหมดของสมการ 4^x - {u + v}(2^x) + {u * v} = 0 "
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
        p, q = rng.choice([(2, 3), (2, 5), (3, 4), (3, 5), (2, 7)])
        val = sp.Rational(p + q, p * q - 1)
        ans_str = str(int(val)) if val.q == 1 else f"{val.p}/{val.q}"
        code = (
            f"p, q = sp.Integer({p}), sp.Integer({q})\n"
            f"assert p * q > 1\n"
            f"ANSWER = sp.trigsimp(sp.tan(sp.atan(sp.Rational(1, p)) + sp.atan(sp.Rational(1, q))))"
        )
        desc = (
            f"กำหนดให้มุม theta = arctan(1/{p}) + arctan(1/{q}) (เขียน \\theta และตัวเลขเศษส่วนให้ครบ ห้ามเว้นว่าง) "
            f"จงหาค่าของ tan(theta) (คำตอบแน่นอน = {ans_str})"
        )
        return MathSeed("trigonometry", desc, ans_str, code, suggested_stars=3, archetype_id=pick)

    if pick == "trig_double_angle":
        a, b, c = rng.choice([(3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25)])
        ans = 2 * a * b
        code = (
            f"s = sp.Rational({a}, {c})\n"
            f"co = sp.sqrt(1 - s**2)\n"
            f"ANSWER = sp.Integer({c**2}) * (2 * s * co)\n"
            f"assert ANSWER > 0"
        )
        desc = (
            f"กำหนดมุมแหลม theta อยู่ในจตุภาคที่ 1 โดย sin(theta) = {a}/{c} "
            f"จงหาค่าของ {c**2} sin(2*theta) (คำตอบแน่นอน = {ans}, 3 ดาว)"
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
        triples = [(3, 4, 5), (6, 8, 10), (5, 12, 13), (8, 15, 17)]
        a1, b1, r1 = rng.choice(triples)
        a2, b2, r2 = rng.choice([(3, 4, 5), (4, 3, 5), (6, 8, 10)])
        n_pow = rng.choice([2, 3])
        ans = (r1**n_pow) * r2
        code = (
            f"z1 = {a1} + {b1}*sp.I\n"
            f"z2 = {a2} - {b2}*sp.I\n"
            f"ANSWER = sp.Abs(z1**{n_pow} * sp.conjugate(z2))\n"
            f"assert ANSWER > 0"
        )
        desc = (
            f"กำหนดจำนวนเชิงซ้อน $z_1 = {a1} + {b1}i$ และ $z_2 = {a2} - {b2}i$ "
            f"จงหาค่าของ $|z_1^{{{n_pow}}} \\cdot \\overline{{z_2}}|$ "
            f"(ใช้สัญลักษณ์ $\\overline{{z_2}}$ เท่านั้น ห้ามใช้ conj หรือ bar; คำตอบแน่นอน = {ans}, 3 ดาว)"
        )
        return MathSeed("complex_numbers", desc, str(ans), code, suggested_stars=3, archetype_id=pick)

    # Archetype 2: Real-coefficient quadratic with complex root p + qi -> find b - a > 0
    p = rng.randint(2, 6)
    q = rng.randint(2, 5)
    a_coef = -2 * p
    b_coef = p**2 + q**2
    ans = b_coef - a_coef
    code = (
        f"p, q = sp.Integer({p}), sp.Integer({q})\n"
        f"a = -2 * p\n"
        f"b = p**2 + q**2\n"
        f"assert b - a > 0\n"
        f"ANSWER = b - a"
    )
    desc = (
        f"กำหนดให้จำนวนเชิงซ้อน $z = {p} + {q}i$ เป็นคำตอบหนึ่งของสมการพหุนาม $x^2 + ax + b = 0$ "
        f"เมื่อ $a, b$ เป็นจำนวนจริง จงหาค่าของ $b - a$ (ใช้ทฤษฎีรากสังยุค; คำตอบแน่นอน = {ans}, 3-4 ดาว)"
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
        det_b = rng.choice([-3, -2, 2, 3])
        k = rng.choice([2, 3])
        det_a = det_b * rng.choice([-2, 2, 3])
        val = sp.Rational((k**3) * (det_a**2), det_b)
        ans = str(int(val)) if val.q == 1 else str(val)
        code = (
            f"det_a, det_b, k, n = sp.Integer({det_a}), sp.Integer({det_b}), sp.Integer({k}), 3\n"
            f"assert det_a != 0 and det_b != 0\n"
            f"ANSWER = (k**n) * (det_a**2) / det_b"
        )
        desc = (
            f"กำหนดเมทริกซ์ A และ B ขนาด 3 x 3 โดย det(A) = {det_a} และ det(B) = {det_b} "
            f"-> จงหาค่าของ det({k} A^2 B^(-1)) (คำตอบแน่นอน = {ans})"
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


def _seed_sequences_series(rng: random.Random) -> MathSeed:
    # 3-4 Star Reverse-Construction across 2 archetypes:
    # (A) Mixed arithmetic + geometric equation a_n + b_n = K: pick integer n > 0 FIRST, compute K
    # (B) Convergent infinite geometric series with shifted start index (n=1 vs n=0)
    if rng.random() < 0.5:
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
        return MathSeed("sequences_series", desc, str(n_true), code, suggested_stars=4)

    num, den = rng.choice([(1, 2), (1, 3), (2, 3), (1, 4), (3, 4), (2, 5)])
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
    return MathSeed("sequences_series", desc, ans, code, suggested_stars=3)


def _seed_analytic_geometry(rng: random.Random) -> MathSeed:
    # 3-4 Star Pythagorean-Triple Conics (Ellipse focal triangle perimeter OR Hyperbola focal length)
    if rng.random() < 0.5:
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
        return MathSeed("analytic_geometry", desc, str(ans), code, suggested_stars=4)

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
    return MathSeed("analytic_geometry", desc, str(ans), code, suggested_stars=3)


def _seed_vectors_3d(rng: random.Random) -> MathSeed:
    # 3-4 Star 3D Vectors: Parallelepiped Volume |u . (v x w)| > 0 OR Parallelogram Area^2 |u x v|^2 > 0
    if rng.random() < 0.5:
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
                return MathSeed("vectors_3d", desc, str(vol), code, suggested_stars=4)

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
            return MathSeed("vectors_3d", desc, str(area_sq), code, suggested_stars=3)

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
    n1 = rng.choice([20, 25, 30])
    n2 = rng.choice([10, 15, 20])
    m1 = rng.randint(55, 72)
    m2 = m1 + rng.choice([6, 9, 12, 15])
    # Ensure combined mean is clean integer or 1-decimal
    total_n = n1 + n2
    total_sum = n1 * m1 + n2 * m2
    combined = sp.Rational(total_sum, total_n)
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
        n = rng.choice([20, 25, 40, 50])
        p_num, p_den = rng.choice([(1, 5), (2, 5), (3, 5), (1, 4), (3, 4)])
        mean_val = sp.Rational(n * p_num, p_den)
        var_val = sp.Rational(n * p_num * (p_den - p_num), p_den**2)
        total = mean_val + var_val
        ans_str = str(int(total)) if total.q == 1 else f"{float(total):.4g}"
        code = (
            f"n, p = sp.Integer({n}), sp.Rational({p_num}, {p_den})\n"
            f"assert 0 < p < 1 and n > 0\n"
            f"ANSWER = n*p + n*p*(1 - p)"
        )
        desc = (
            f"ตัวแปรสุ่ม X มีการแจกแจงทวินาม B(n={n}, p={p_num}/{p_den}) "
            f"จงหาผลบวกของค่าคาดหมาย E(X) กับความแปรปรวน Var(X) (คำตอบแน่นอน = {ans_str})"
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
    n = rng.choice([5, 6, 7])
    k = rng.choice([2, 3])
    a = rng.choice([2, 3])
    b = rng.choice([1, 2])
    ans = int(sp.binomial(n, k) * (a**k) * (b ** (n - k)))
    code = (
        f"n, k, a, b = {n}, {k}, {a}, {b}\n"
        f"ANSWER = sp.binomial(n, k) * (a**k) * (b**(n - k))\n"
        f"assert ANSWER > 0"
    )
    desc = (
        f"จงหาสัมประสิทธิ์ของพจน์ $x^{k}$ จากการกระจาย $({a}x + {b})^{n}$ "
        f"(ใช้ทฤษฎีบททวินาม; คำตอบแน่นอน = {ans}, 3 ดาว)"
    )
    return MathSeed("counting", desc, str(ans), code, suggested_stars=3, archetype_id=pick)


def _seed_probability(rng: random.Random) -> MathSeed:
    red = rng.randint(4, 6)
    blue = rng.randint(3, 5)
    total = red + blue
    prob = sp.Rational(sp.binomial(red, 2), sp.binomial(total, 2))
    ans_str = f"{prob.p}/{prob.q}"
    code = (
        f"red, blue = {red}, {blue}\n"
        f"total = red + blue\n"
        f"ANSWER = sp.binomial(red, 2) / sp.binomial(total, 2)\n"
        f"assert 0 < ANSWER < 1"
    )
    desc = (
        f"กล่องใบหนึ่งมีลูกบอลสีแดง {red} ลูก และสีน้ำเงิน {blue} ลูก สุ่มหยิบพร้อมกัน 2 ลูก "
        f"จงหาความน่าจะเป็นที่จะได้ลูกบอลสีแดงทั้ง 2 ลูก (คำตอบแน่นอน = {ans_str})"
    )
    return MathSeed("probability", desc, ans_str, code, suggested_stars=2)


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
    c = rng.randint(2, 6)
    b_true = c  # a = 1 -> 1*c + b = 2c -> b = c > 0 always!
    code = (
        f"x, b = sp.symbols('x b')\n"
        f"lim_val = sp.limit((x**2 - {c**2}) / (x - {c}), x, {c})\n"
        f"sol_b = sp.solve(sp.Eq(x + b, lim_val).subs(x, {c}), b)[0]\n"
        f"assert sol_b > 0\n"
        f"ANSWER = sol_b"
    )
    desc = (
        f"กำหนดฟังก์ชัน f(x) = (x^2 - {c**2})/(x - {c}) เมื่อ x != {c} และ f(x) = x + b เมื่อ x = {c} "
        f"ถ้า f ต่อเนื่องที่ x = {c} จงหาค่าของ b (คำตอบแน่นอน = {b_true}, 3 ดาว)"
    )
    return MathSeed("calculus", desc, str(b_true), code, suggested_stars=3, archetype_id=pick)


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
) -> MathSeed | None:
    """Return a SymPy-preverified parameter seed covering all 16 Syllabus 2560 chapters across Levels 1-3."""
    fn = _SEEDERS.get(chapter_id)
    if fn is None:
        return None
    rng = random.Random(seed)
    import inspect

    if "exclude" in inspect.signature(fn).parameters:
        base = fn(rng, exclude=exclude_archetypes)  # type: ignore[call-arg]
    else:
        base = fn(rng)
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

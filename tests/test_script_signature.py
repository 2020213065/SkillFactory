"""
PR-2 单元测试：脚本签名 + 连续窗口判定
不依赖 MongoDB，纯函数验证。

运行：python -m tests.test_script_signature
"""

from __future__ import annotations

from src.services.evolution.script_signature import (
    compute_signature, hamming_distance, is_similar,
)


def test_same_code_same_signature():
    code = "def foo(x):\n    return x + 1\n"
    assert compute_signature(code, "python") == compute_signature(code, "python")
    print("✓ 相同代码 → 相同签名")


def test_rename_variable_still_similar():
    a = "def foo(x):\n    return x + 1\n"
    b = "def bar(y):\n    return y + 1\n"
    dist = hamming_distance(compute_signature(a, "python"), compute_signature(b, "python"))
    print(f"  变量/函数名不同 Hamming={dist}")
    assert is_similar(compute_signature(a, "python"), compute_signature(b, "python"), 3), \
        f"改名不该造成大差异，实际 dist={dist}"
    print("✓ 改变量名/函数名 → 仍判定为相似")


def test_change_string_literal_still_similar():
    a = "print('hello world')\n"
    b = "print('goodbye universe')\n"
    sig_a = compute_signature(a, "python")
    sig_b = compute_signature(b, "python")
    dist = hamming_distance(sig_a, sig_b)
    print(f"  字符串字面量不同 Hamming={dist}")
    assert is_similar(sig_a, sig_b, 3), f"字面量不该大差异，实际 dist={dist}"
    print("✓ 改字符串字面量 → 仍判定为相似")


def test_structure_change_is_different():
    a = "def foo(x):\n    return x + 1\n"
    b = "def foo(x):\n    for i in range(x):\n        yield i * 2\n"
    sig_a = compute_signature(a, "python")
    sig_b = compute_signature(b, "python")
    dist = hamming_distance(sig_a, sig_b)
    print(f"  结构不同 Hamming={dist}")
    assert not is_similar(sig_a, sig_b, 3), f"结构不同应判不相似，实际 dist={dist}"
    print("✓ 结构不同 → 判定为不相似")


def test_non_python_fallback():
    a = "echo 'hello'\n# comment\nls -la\n"
    b = "echo 'hello'\nls -la\n"
    sig_a = compute_signature(a, "bash")
    sig_b = compute_signature(b, "bash")
    dist = hamming_distance(sig_a, sig_b)
    print(f"  bash 仅差注释 Hamming={dist}")
    assert is_similar(sig_a, sig_b, 5), f"仅差注释不该大差异，实际 dist={dist}"
    print("✓ 非 Python 脚本走通用归一化")


def test_freezer_cluster_detection():
    """测试 ScriptFreezer._find_consecutive_clusters 的纯函数逻辑"""
    # 构造 3 个 usage，每个都带一段相似的脚本
    from types import SimpleNamespace

    class FakeService:
        mongo = None

    from src.services.evolution.script_freezer import ScriptFreezer
    freezer = ScriptFreezer(FakeService())  # type: ignore

    usages = [
        SimpleNamespace(usage_id=f"u{i}", scripts_written=[
            {
                "filename": "x.py", "language": "python",
                "purpose": "p", "code": code,
            }
        ])
        for i, code in enumerate([
            "def a(x):\n    return x+1\n",
            "def b(y):\n    return y+1\n",
            "def c(z):\n    return z+1\n",
        ])
    ]
    clusters = freezer._find_consecutive_clusters(usages)  # type: ignore
    assert len(clusters) == 1, f"应识别出 1 个 cluster，实际 {len(clusters)}"
    assert len(clusters[0]) == 3
    print("✓ 连续 3 次相似脚本 → 正确识别为 1 个 cluster")

    # 负例：第 2 次换成完全不同的脚本
    usages2 = [
        SimpleNamespace(usage_id="u0", scripts_written=[
            {"filename": "x.py", "language": "python", "purpose": "", "code": "def a(x):\n    return x+1\n"}
        ]),
        SimpleNamespace(usage_id="u1", scripts_written=[
            {"filename": "x.py", "language": "python", "purpose": "",
             "code": "class Foo:\n    def __init__(self):\n        self.data=[]\n    def add(self,v):\n        self.data.append(v)\n"}
        ]),
        SimpleNamespace(usage_id="u2", scripts_written=[
            {"filename": "x.py", "language": "python", "purpose": "", "code": "def c(z):\n    return z+1\n"}
        ]),
    ]
    clusters2 = freezer._find_consecutive_clusters(usages2)  # type: ignore
    assert len(clusters2) == 0, f"中间脚本不同应无 cluster，实际 {len(clusters2)}"
    print("✓ 中间脚本语义不同 → 正确不触发固化")


if __name__ == "__main__":
    tests = [
        test_same_code_same_signature,
        test_rename_variable_still_similar,
        test_change_string_literal_still_similar,
        test_structure_change_is_different,
        test_non_python_fallback,
        test_freezer_cluster_detection,
    ]
    for t in tests:
        print(f"\n--- {t.__name__} ---")
        t()
    print("\n全部通过 ✅")

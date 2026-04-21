"""
ScriptSignature —— 脚本"语义相同"判定

核心思路：
- Python：ast.parse → 抹变量名/常量字面量 → 结构化 dump → 64-bit simhash
- 非 Python：whitespace/comment 归一化 → token-shingle → 64-bit simhash
- 对比用 Hamming 距离，默认阈值 3（64 位下约 ≥95% 相似）

接口稳定性：
- compute_signature(code, language) -> (signature_hex: str, tokens: list[str])
- hamming_distance(a_hex, b_hex) -> int
- is_similar(a_hex, b_hex, threshold=3) -> bool

不依赖外部库（纯标准库），避免引入 simhash/mmh3 依赖。
"""

from __future__ import annotations

import ast
import hashlib
import re
from typing import Iterable


# ----------------- Python AST 归一化 -----------------

class _PyNormalizer(ast.NodeTransformer):
    """
    把 AST 里的"易变细节"替换为占位符：
    - 变量/参数/属性名 → NAME
    - 字符串/数字字面量 → STR / NUM
    - 注释（ast 不保留，天然去掉）
    """

    def visit_Name(self, node: ast.Name) -> ast.AST:
        return ast.copy_location(ast.Name(id="NAME", ctx=node.ctx), node)

    def visit_arg(self, node: ast.arg) -> ast.AST:
        new = ast.arg(arg="NAME", annotation=self.visit(node.annotation) if node.annotation else None)
        return ast.copy_location(new, node)

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        self.generic_visit(node)
        node.attr = "ATTR"
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, str):
            return ast.copy_location(ast.Constant(value="STR"), node)
        if isinstance(node.value, (int, float, complex)):
            return ast.copy_location(ast.Constant(value=0), node)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.name = "FUNC"
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.name = "FUNC"
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        self.generic_visit(node)
        node.name = "CLS"
        return node


def _tokenize_python(code: str) -> list[str]:
    """Python 专用：AST 归一化后 dump 为 token 序列"""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return _tokenize_generic(code)
    tree = _PyNormalizer().visit(tree)
    ast.fix_missing_locations(tree)
    dumped = ast.dump(tree, annotate_fields=False, include_attributes=False)
    # 按非字母数字切 token
    return [t for t in re.split(r"[^A-Za-z0-9_]+", dumped) if t]


# ----------------- 非 Python 归一化 -----------------

_COMMENT_PATTERNS = [
    re.compile(r"#.*?$", re.MULTILINE),          # shell / python
    re.compile(r"//.*?$", re.MULTILINE),         # js / go / java
    re.compile(r"/\*.*?\*/", re.DOTALL),         # c-style block
]


def _tokenize_generic(code: str) -> list[str]:
    text = code
    for p in _COMMENT_PATTERNS:
        text = p.sub(" ", text)
    text = text.lower()
    tokens = [t for t in re.split(r"[^a-z0-9_]+", text) if t]
    # 用 3-gram shingle 降低局部扰动敏感度
    if len(tokens) < 3:
        return tokens
    return [" ".join(tokens[i : i + 3]) for i in range(len(tokens) - 2)]


# ----------------- simhash -----------------

_BITS = 64
_MASK = (1 << _BITS) - 1


def _token_hash(token: str) -> int:
    h = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "big") & _MASK


def _simhash(tokens: Iterable[str]) -> int:
    v = [0] * _BITS
    count = 0
    for tok in tokens:
        count += 1
        h = _token_hash(tok)
        for i in range(_BITS):
            if h & (1 << i):
                v[i] += 1
            else:
                v[i] -= 1
    if count == 0:
        return 0
    sig = 0
    for i in range(_BITS):
        if v[i] > 0:
            sig |= 1 << i
    return sig


# ----------------- 对外 API -----------------

def compute_signature(code: str, language: str = "python") -> str:
    """
    返回 64-bit simhash 的 16 位 hex 字符串。
    """
    if language.lower() in ("python", "py"):
        tokens = _tokenize_python(code)
    else:
        tokens = _tokenize_generic(code)
    if not tokens:
        # 空 token 兜底为 code 自身 md5 前 16 位，避免全部相似
        return hashlib.md5(code.encode("utf-8")).hexdigest()[:16]
    sig = _simhash(tokens)
    return f"{sig:016x}"


def hamming_distance(a_hex: str, b_hex: str) -> int:
    try:
        a = int(a_hex, 16)
        b = int(b_hex, 16)
    except ValueError:
        return _BITS  # 视为完全不同
    return bin(a ^ b).count("1")


def is_similar(a_hex: str, b_hex: str, threshold: int = 3) -> bool:
    return hamming_distance(a_hex, b_hex) <= threshold

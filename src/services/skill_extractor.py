"""
向后兼容入口 —— 旧路径 src.services.skill_extractor 仍可 import SkillExtractor

真实实现已迁移至 src.services.extractors.skill_extractor
本文件保留只是为了不破坏旧代码（例如 skill_service.py 中的引用）。
"""

from src.services.extractors.skill_extractor import SkillExtractor

__all__ = ["SkillExtractor"]
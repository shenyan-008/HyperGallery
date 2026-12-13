"""
搜索服务

支持 FTS5 trigram 全文搜索（全语言支持，百万级毫秒响应）+ LIKE 降级。
描述搜索查询 descriptions.db（FileDescription），文件名搜索查询 files.db（File）。
"""
import re
import logging

from sqlalchemy import text
from models.database import File, get_engine

logger = logging.getLogger(__name__)


def build_search_query(session, query_str: str, search_type: str):
    """
    构建搜索查询。

    优先使用 FTS5 trigram 全文索引（全语言支持），
    搜索词不足 3 字符时自动降级为 LIKE 模糊匹配。

    支持搜索表达式:
    - 关键词: FTS5 MATCH（trigram 子串匹配）
    - "精确匹配": 双引号包裹
    - A AND B: 同时包含
    - A OR B: 包含任一
    - NOT A: 不包含
    - *.jpg: 通配符（降级 LIKE）
    """
    base_query = session.query(File)

    # 描述搜索 → 查 descriptions.db
    if search_type == 'description':
        return _search_by_description(session, base_query, query_str)

    # 通配符表达式不走 FTS5
    if '*' in query_str:
        if search_type == 'filename':
            return _apply_expression(base_query, query_str, File.filename)
        return base_query

    # 尝试 FTS5 全文搜索（仅 filename）
    try:
        return _build_fts5_query(session, base_query, query_str, search_type)
    except Exception as e:
        logger.debug("FTS5 降级为 LIKE: %s", e)
        col = File.filename
        return _apply_expression(base_query, query_str, col)


def _build_fts5_query(session, base_query, query_str: str, search_type: str):
    """使用 FTS5 trigram 索引查询（全语言子串匹配）"""
    # 构建 FTS5 MATCH 表达式（< 3 字符会抛出 ValueError）
    fts_expr = _to_fts5_match(query_str)

    # FTS5 只索引 filename（描述已拆到 descriptions.db，走独立查询）
    if search_type == 'filename':
        fts_column = 'filename'
    else:
        fts_column = 'files_fts'

    # 使用 FTS5 MATCH 查找匹配的 rowid
    engine = get_engine()
    with engine.connect() as conn:
        result = conn.execute(text(
            f"SELECT rowid FROM files_fts WHERE {fts_column} MATCH :query "
            f"ORDER BY rank LIMIT 10000"
        ), {"query": fts_expr})
        matched_ids = [row[0] for row in result]

    if not matched_ids:
        return base_query.filter(File.id == -1)  # trigram: 真正无匹配结果

    return base_query.filter(File.id.in_(matched_ids))


def _to_fts5_match(query_str: str) -> str:
    """将搜索表达式转为 FTS5 trigram MATCH 语法。

    trigram 分词器支持任意语言的子串匹配，但要求每个搜索词 ≥ 3 个 Unicode 字符。
    不满足时抛出 ValueError，由调用方降级为 LIKE。
    """
    expr = query_str.strip()

    # 双引号精确匹配
    if expr.startswith('"') and expr.endswith('"'):
        inner = expr[1:-1]
        if len(inner) < 3:
            raise ValueError(f"trigram: term too short ({len(inner)} chars)")
        return expr

    # AND/OR/NOT 布尔表达式
    if re.search(r'\b(AND|OR|NOT)\b', expr):
        # 提取纯搜索词（去掉运算符），检查最短长度
        clean = re.sub(r'\b(AND|OR|NOT)\b', ' ', expr)
        terms = [t.strip('"') for t in clean.split() if t.strip('" ')]
        if any(len(t) < 3 for t in terms):
            raise ValueError("trigram: some terms too short")
        return expr

    # 普通关键词
    terms = expr.split()
    if any(len(t) < 3 for t in terms):
        raise ValueError("trigram: term too short")

    if len(terms) == 1:
        return f'"{expr}"'
    return ' AND '.join(f'"{t}"' for t in terms)


# ── 描述搜索（查 descriptions.db）──

def _search_by_description(session, base_query, query_str: str):
    """在 descriptions.db 中搜索描述内容，返回匹配的 File 查询"""
    from models.database import get_desc_session, FileDescription

    desc_session = get_desc_session()
    try:
        desc_query = desc_session.query(FileDescription.file_id)
        desc_query = _apply_expression(desc_query, query_str, FileDescription.content)
        matched_ids = [row[0] for row in desc_query.all()]
    finally:
        desc_session.close()

    if not matched_ids:
        return base_query.filter(File.id == -1)

    return base_query.filter(File.id.in_(matched_ids))


# ── LIKE 降级方案（保留原有逻辑） ──

def _apply_expression(query, expr: str, column):
    """解析并应用搜索表达式（LIKE 降级）"""
    expr = expr.strip()

    if ' AND ' in expr.upper():
        parts = re.split(r'\s+AND\s+', expr, flags=re.IGNORECASE)
        for part in parts:
            part = part.strip()
            if part:
                query = query.filter(_build_single_condition(column, part))
        return query

    if ' OR ' in expr.upper():
        parts = re.split(r'\s+OR\s+', expr, flags=re.IGNORECASE)
        conditions = []
        for part in parts:
            part = part.strip()
            if part:
                conditions.append(_build_single_condition(column, part))
        if conditions:
            from sqlalchemy import or_
            query = query.filter(or_(*conditions))
        return query

    if expr.upper().startswith('NOT '):
        remainder = expr[4:].strip()
        if remainder:
            query = query.filter(~_build_single_condition(column, remainder))
        return query

    query = query.filter(_build_single_condition(column, expr))
    return query


def _build_single_condition(column, term: str):
    """构建单个 LIKE 搜索条件"""
    term = term.strip()

    if term.startswith('"') and term.endswith('"') and len(term) > 2:
        return column == term[1:-1]

    if term.upper().startswith('NOT '):
        return ~_build_single_condition(column, term[4:].strip())

    if '*' in term:
        return column.like(term.replace('*', '%'))

    return column.like(f'%{term}%')

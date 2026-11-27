"""Tree-sitter chunker for Python, Go, TypeScript and JavaScript.

Each top-level function, class, type and method becomes its own chunk. Methods are named
``Class.method`` (Go methods use the receiver type). A class that contains methods gets a
"header" chunk with its signature, docstring and fields, plus one chunk per method. Runs of
other top-level statements (imports, constants, script code) become ``module`` chunks, so
nothing in the file is dropped. Comments directly above a definition are attached to it,
because doc comments are often the best match for a natural-language query.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import tree_sitter as ts

from coderag.chunking.text import slice_region
from coderag.languages import display_language
from coderag.models import Chunk


@cache
def _language(name: str) -> ts.Language:
    if name == "python":
        import tree_sitter_python as mod

        return ts.Language(mod.language())
    if name == "go":
        import tree_sitter_go as mod

        return ts.Language(mod.language())
    if name == "javascript":
        import tree_sitter_javascript as mod

        return ts.Language(mod.language())
    if name in ("typescript", "tsx"):
        import tree_sitter_typescript as mod

        fn = mod.language_tsx if name == "tsx" else mod.language_typescript
        return ts.Language(fn())
    raise ValueError(f"no tree-sitter grammar for {name!r}")


def parser_for(language: str) -> ts.Parser:
    return ts.Parser(_language(language))


@dataclass
class _Def:
    kind: str  # function | method | class | type
    name: str
    # For classes: the body node whose children may be methods.
    body: ts.Node | None = None


_COMMENT_TYPES = frozenset({"comment", "line_comment", "block_comment"})
_JS_FUNCTION_VALUES = frozenset(
    {"arrow_function", "function_expression", "function", "generator_function"}
)


def _text(node: ts.Node | None) -> str:
    if node is None or node.text is None:
        return ""
    return node.text.decode("utf-8", errors="replace")


def _classify_python(node: ts.Node, in_class: bool) -> _Def | None:
    if node.type == "decorated_definition":
        inner = node.child_by_field_name("definition")
        return _classify_python(inner, in_class) if inner is not None else None
    if node.type == "function_definition":
        name = _text(node.child_by_field_name("name"))
        return _Def("method" if in_class else "function", name)
    if node.type == "class_definition":
        return _Def(
            "class", _text(node.child_by_field_name("name")), node.child_by_field_name("body")
        )
    return None


def _go_receiver_type(node: ts.Node) -> str:
    receiver = node.child_by_field_name("receiver")
    if receiver is None:
        return ""
    for param in receiver.named_children:
        typ = param.child_by_field_name("type")
        while typ is not None and typ.type in ("pointer_type", "generic_type"):
            nxt = typ.child_by_field_name("type")
            typ = (
                nxt if nxt is not None else (typ.named_children[0] if typ.named_children else None)
            )
        if typ is not None:
            return _text(typ)
    return ""


def _classify_go(node: ts.Node, in_class: bool) -> _Def | None:
    if node.type == "function_declaration":
        return _Def("function", _text(node.child_by_field_name("name")))
    if node.type == "method_declaration":
        name = _text(node.child_by_field_name("name"))
        recv = _go_receiver_type(node)
        return _Def("method", f"{recv}.{name}" if recv else name)
    if node.type == "type_declaration":
        names = [
            _text(spec.child_by_field_name("name"))
            for spec in node.named_children
            if spec.type in ("type_spec", "type_alias")
        ]
        if names:
            return _Def("type", ", ".join(n for n in names if n))
    return None


def _classify_js(node: ts.Node, in_class: bool) -> _Def | None:
    t = node.type
    if t == "export_statement":
        decl = node.child_by_field_name("declaration")
        if decl is None:
            # `export default function () {}` puts the function under `value`.
            decl = node.child_by_field_name("value")
        found = _classify_js(decl, in_class) if decl is not None else None
        if found is not None and not found.name:
            found.name = "default"
        return found
    if t in ("function_declaration", "generator_function_declaration", "function_signature"):
        return _Def("function", _text(node.child_by_field_name("name")))
    if t in ("class_declaration", "abstract_class_declaration", "class"):
        return _Def(
            "class", _text(node.child_by_field_name("name")), node.child_by_field_name("body")
        )
    if t in ("interface_declaration", "type_alias_declaration", "enum_declaration"):
        return _Def("type", _text(node.child_by_field_name("name")))
    if t == "internal_module":  # TS `namespace Foo {}`
        return _Def(
            "class", _text(node.child_by_field_name("name")), node.child_by_field_name("body")
        )
    if in_class and t == "method_definition":
        return _Def("method", _text(node.child_by_field_name("name")))
    if in_class and t in ("public_field_definition", "field_definition"):
        value = node.child_by_field_name("value")
        if value is not None and value.type in _JS_FUNCTION_VALUES:
            name = node.child_by_field_name("name") or node.child_by_field_name("property")
            return _Def("method", _text(name))
        return None
    if t in ("lexical_declaration", "variable_declaration"):
        declarators = [c for c in node.named_children if c.type == "variable_declarator"]
        if len(declarators) == 1:
            value = declarators[0].child_by_field_name("value")
            if value is not None and value.type in _JS_FUNCTION_VALUES:
                return _Def("function", _text(declarators[0].child_by_field_name("name")))
            if value is not None and value.type == "class":
                return _Def(
                    "class",
                    _text(declarators[0].child_by_field_name("name")),
                    value.child_by_field_name("body"),
                )
    return None


_CLASSIFIERS = {
    "python": _classify_python,
    "go": _classify_go,
    "javascript": _classify_js,
    "typescript": _classify_js,
    "tsx": _classify_js,
}


class _Walker:
    def __init__(self, path: str, language: str, source: str, max_lines: int, overlap: int):
        self.path = path
        self.parser_language = language
        self.language = display_language(language)
        self.lines = source.splitlines()
        self.max_lines = max_lines
        self.overlap = overlap
        self.classify = _CLASSIFIERS[language]
        self.chunks: list[Chunk] = []

    def emit(self, start: int, end: int, kind: str, symbol: str) -> None:
        end = min(end, len(self.lines))
        if end < start:
            return
        self.chunks.extend(
            slice_region(
                self.path,
                self.language,
                self.lines,
                start,
                end,
                kind,
                symbol,
                self.max_lines,
                self.overlap,
            )
        )

    def walk(
        self,
        children: list[ts.Node],
        owner: str = "",
        lead: tuple[int, int] | None = None,
    ) -> None:
        """Chunk a sequence of sibling nodes (a module, or the body of a class).

        ``owner`` is the enclosing class name. ``lead`` is a line range (the class
        signature) that should open the first non-definition run.
        """
        in_class = bool(owner)
        gap_kind = "class" if in_class else "module"
        gap: list[int] | None = list(lead) if lead else None
        comment_start: int | None = None
        comment_end: int | None = None

        def flush() -> None:
            nonlocal gap
            if gap is not None:
                self.emit(gap[0], gap[1], gap_kind, owner)
                gap = None

        for node in children:
            start, end = node.start_point[0] + 1, node.end_point[0] + 1
            if node.type in _COMMENT_TYPES:
                if comment_end is not None and start > comment_end + 1:
                    # Blank line between comment blocks: the earlier one is not a doc comment.
                    gap = _extend(gap, comment_start, comment_end)
                    comment_start = None
                if comment_start is None:
                    comment_start = start
                comment_end = end
                continue

            found = self.classify(node, in_class)
            if found is None:
                if comment_start is not None:
                    gap = _extend(gap, comment_start, comment_end)
                    comment_start = comment_end = None
                gap = _extend(gap, start, end)
                continue

            def_start = start
            if comment_start is not None and comment_end is not None and comment_end + 1 >= start:
                def_start = comment_start
            elif comment_start is not None:
                gap = _extend(gap, comment_start, comment_end)
            comment_start = comment_end = None
            flush()
            self.definition(node, found, owner, def_start, end)

        if comment_start is not None:
            gap = _extend(gap, comment_start, comment_end)
        flush()

    def definition(self, node: ts.Node, d: _Def, owner: str, start: int, end: int) -> None:
        symbol = f"{owner}.{d.name}" if owner and d.kind == "method" else d.name
        body = d.body
        if d.kind != "class" or body is None:
            self.emit(start, end, d.kind, symbol)
            return
        members = body.named_children
        has_methods = any(self.classify(m, True) is not None for m in members)
        if not has_methods:
            self.emit(start, end, "class", symbol)
            return
        # Signature line(s) up to where the body starts; Python bodies start on the next line.
        header_end = body.start_point[0] + 1
        if self.parser_language == "python" and members:
            header_end = max(start, members[0].start_point[0])
        self.walk(members, owner=symbol, lead=(start, header_end))


def _extend(gap: list[int] | None, start: int | None, end: int | None) -> list[int] | None:
    if start is None or end is None:
        return gap
    if gap is None:
        return [start, end]
    gap[1] = max(gap[1], end)
    return gap


def chunk_code(
    path: str, language: str, source: str, max_lines: int = 120, overlap: int = 10
) -> list[Chunk]:
    tree = parser_for(language).parse(source.encode("utf-8"))
    walker = _Walker(path, language, source, max_lines, overlap)
    walker.walk(tree.root_node.children)
    return walker.chunks

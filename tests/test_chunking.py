import textwrap

import pytest

from coderag.chunking import chunk_file
from coderag.chunking.ast import chunk_code
from coderag.chunking.markdown import chunk_markdown
from coderag.chunking.text import chunk_lines, windows


def _defs(chunks):
    """(kind, symbol, start, end) for everything except module-level glue."""
    return [(c.kind, c.symbol, c.start_line, c.end_line) for c in chunks if c.kind != "module"]


def test_python_functions_classes_and_methods():
    src = textwrap.dedent(
        '''\
        import os


        def top(a):
            return a


        @decorator
        def decorated():
            pass


        class Repo:
            """Docs."""

            root = "/"

            def load(self):
                return 1

            def save(self):
                return 2
        '''
    )
    chunks = chunk_code("m.py", "python", src)
    assert _defs(chunks) == [
        ("function", "top", 4, 5),
        ("function", "decorated", 8, 10),  # decorator line included
        ("class", "Repo", 13, 16),  # header: signature, docstring and fields
        ("method", "Repo.load", 18, 19),
        ("method", "Repo.save", 21, 22),
    ]
    module = [c for c in chunks if c.kind == "module"]
    assert module and module[0].text == "import os"


def test_python_class_without_methods_is_one_chunk():
    src = "class Point:\n    x: int\n    y: int\n"
    assert _defs(chunk_code("p.py", "python", src)) == [("class", "Point", 1, 3)]


def test_go_functions_methods_types_with_doc_comments():
    src = textwrap.dedent(
        """\
        package shop

        // Order is a purchase.
        type Order struct {
        \tID int
        }

        // Total adds up the order.
        func (o *Order) Total() int {
        \treturn 0
        }

        func NewOrder() *Order {
        \treturn &Order{}
        }
        """
    )
    assert _defs(chunk_code("o.go", "go", src)) == [
        ("type", "Order", 3, 6),
        ("method", "Order.Total", 8, 11),  # pointer receiver resolved to Order
        ("function", "NewOrder", 13, 15),
    ]


def test_typescript_class_interface_and_arrow_function():
    src = textwrap.dedent(
        """\
        export interface Opts {
          url: string;
        }

        export class Client {
          private n = 0;

          send(body: string): void {
            this.n++;
          }

          close = () => {
            this.n = 0;
          };
        }

        export const helper = (x: number) => x * 2;

        function plain(): number {
          return 1;
        }
        """
    )
    assert _defs(chunk_code("c.ts", "typescript", src)) == [
        ("type", "Opts", 1, 3),
        ("class", "Client", 5, 6),
        ("method", "Client.send", 8, 10),
        ("method", "Client.close", 12, 14),
        ("function", "helper", 17, 17),
        ("function", "plain", 19, 21),
    ]


def test_tsx_is_parsed_and_reported_as_typescript():
    src = "export function Hello() {\n  return <div>hi</div>;\n}\n"
    chunks = chunk_code("h.tsx", "tsx", src)
    assert _defs(chunks) == [("function", "Hello", 1, 3)]
    assert chunks[0].language == "typescript"


def test_javascript_functions_and_class_methods():
    src = textwrap.dedent(
        """\
        function a() {
          return 1;
        }

        class Box {
          open() {}
        }

        const b = function () {};
        """
    )
    assert _defs(chunk_code("b.js", "javascript", src)) == [
        ("function", "a", 1, 3),
        ("class", "Box", 5, 5),
        ("method", "Box.open", 6, 6),
        ("function", "b", 9, 9),
    ]


def test_detached_comment_is_not_glued_to_next_definition():
    src = "// license header\n\nfunction f() {}\n"
    chunks = chunk_code("f.js", "javascript", src)
    assert _defs(chunks) == [("function", "f", 3, 3)]
    assert chunks[0].kind == "module" and "license" in chunks[0].text


def test_oversized_function_is_split_with_overlap():
    body = "\n".join(f"    x{i} = {i}" for i in range(50))
    src = f"def big():\n{body}\n"
    chunks = chunk_code("big.py", "python", src, max_lines=20, overlap=5)
    assert all(c.symbol == "big" and c.kind == "function" for c in chunks)
    assert [(c.start_line, c.end_line) for c in chunks] == [(1, 20), (16, 35), (31, 50), (46, 51)]


def test_every_line_of_a_file_is_covered():
    src = "import a\n\nX = 1\n\ndef f():\n    pass\n\nprint(f())\n"
    chunks = chunk_code("s.py", "python", src)
    covered = set()
    for c in chunks:
        covered.update(range(c.start_line, c.end_line + 1))
    non_blank = {i for i, line in enumerate(src.splitlines(), 1) if line.strip()}
    assert non_blank <= covered


def test_chunk_text_matches_its_line_range():
    src = "def one():\n    return 1\n\n\ndef two():\n    return 2\n"
    lines = src.splitlines()
    for c in chunk_code("t.py", "python", src):
        assert c.text == "\n".join(lines[c.start_line - 1 : c.end_line])


def test_markdown_splits_by_heading_and_ignores_fenced_hashes():
    md = "# Title\nintro\n## A\n```\n# not a heading\n```\n## B\nb text\n"
    chunks = chunk_markdown("r.md", md)
    assert [(c.symbol, c.start_line, c.end_line) for c in chunks] == [
        ("Title", 1, 2),
        ("Title > A", 3, 6),
        ("Title > B", 7, 8),
    ]


def test_markdown_preamble_before_first_heading():
    chunks = chunk_markdown("r.md", "preamble\n\n# H\nbody\n")
    assert chunks[0].symbol == "" and chunks[0].text.startswith("preamble")
    assert chunks[1].symbol == "H"


@pytest.mark.parametrize(
    ("start", "end", "size", "overlap", "expected"),
    [
        (1, 5, 10, 2, [(1, 5)]),
        (1, 10, 4, 1, [(1, 4), (4, 7), (7, 10)]),
        (1, 9, 4, 0, [(1, 4), (5, 8), (9, 9)]),
    ],
)
def test_windows(start, end, size, overlap, expected):
    assert windows(start, end, size, overlap) == expected


def test_line_fallback_for_unknown_structure():
    text = "\n".join(f"line {i}" for i in range(1, 26))
    chunks = chunk_lines("x.txt", "text", text, window=10, overlap=0)
    assert [(c.start_line, c.end_line) for c in chunks] == [(1, 10), (11, 20), (21, 25)]
    assert {c.kind for c in chunks} == {"text"}


def test_chunk_file_dispatch_and_empty_files():
    assert chunk_file("e.py", "python", "   \n") == []
    assert chunk_file("n.md", "markdown", "# T\n")[0].kind == "section"
    assert chunk_file("n.yaml", "yaml", "a: 1\n")[0].kind == "text"


def test_chunk_ids_are_deterministic_and_content_sensitive():
    a1 = chunk_code("a.py", "python", "def f():\n    return 1\n")[0]
    a2 = chunk_code("a.py", "python", "def f():\n    return 1\n")[0]
    b = chunk_code("a.py", "python", "def f():\n    return 2\n")[0]
    assert a1.id == a2.id
    assert a1.id != b.id

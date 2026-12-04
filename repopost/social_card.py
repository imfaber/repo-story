"""A deterministic 1200x630 social card (SVG) for the generated post."""

from __future__ import annotations

from html import escape

from .models import RunResult


def render_social_card(result: RunResult) -> str:
    score = result.drafts[-1].critique.total if result.drafts else 0
    files = result.overview.files
    chunks = result.overview.chunks_indexed
    tools = result.overview.tools_available
    loc = result.overview.code_loc or result.overview.loc
    retrieval = result.retrieval.get("mode", "bm25")
    title = escape(result.project_name)
    title_size = 76 if len(title) <= 24 else 56 if len(title) <= 38 else 42
    self_analysis = getattr(result, "self_analysis", True)
    if self_analysis:
        eyebrow = "AI ACADEMY ENGINEERING TRACK · CIKLUM"
        subtitle = "A self-reflective repository-to-LinkedIn agent"
        quote_one = "Fluent prose is cheap."
        quote_two = "Traceable prose is the hard part."
        third_value, third_label = tools, "agent tools"
        footer = "Python · BM25 + BGE · tool calling · rubric reflection · offline evaluation"
    else:
        eyebrow = "PROJECT SNAPSHOT"
        subtitle = "A repository explained from its own evidence"
        quote_one = "The code is the source."
        quote_two = "The post is the evidence."
        third_value, third_label = f"{loc:,}", "lines of code"
        languages = ", ".join(list(result.overview.by_language)[:3]) or "source"
        footer = f"{languages} · evidence ledger · rubric reflection · offline evaluation"

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630" role="img" aria-label="{title} project card">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#080d1a"/>
      <stop offset="55%" stop-color="#0d1730"/>
      <stop offset="100%" stop-color="#101f3d"/>
    </linearGradient>
    <linearGradient id="accent" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#2dd4bf"/>
      <stop offset="100%" stop-color="#60a5fa"/>
    </linearGradient>
    <pattern id="grid" width="40" height="40" patternUnits="userSpaceOnUse">
      <path d="M 40 0 L 0 0 0 40" fill="none" stroke="#1e293b" stroke-width="0.6" opacity="0.55"/>
    </pattern>
  </defs>
  <rect width="1200" height="630" fill="url(#bg)"/>
  <rect width="1200" height="630" fill="url(#grid)"/>
  <circle cx="1060" cy="80" r="190" fill="#2dd4bf" opacity="0.06"/>
  <circle cx="1120" cy="560" r="240" fill="#60a5fa" opacity="0.05"/>

  <text x="72" y="104" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="20" letter-spacing="3">{eyebrow}</text>
  <text x="72" y="190" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="{title_size}" font-weight="700">{title}</text>
  <text x="74" y="238" fill="#cbd5e1" font-family="Segoe UI, Arial, sans-serif" font-size="28">{subtitle}</text>

  <rect x="72" y="286" width="600" height="2" fill="url(#accent)" opacity="0.9"/>
  <text x="72" y="338" fill="#e2e8f0" font-family="Segoe UI, Arial, sans-serif" font-size="28" font-style="italic">{quote_one}</text>
  <text x="72" y="374" fill="#e2e8f0" font-family="Segoe UI, Arial, sans-serif" font-size="28" font-style="italic">{quote_two}</text>

  <g font-family="Segoe UI, Arial, sans-serif">
    <g transform="translate(72, 402)">
      <rect width="132" height="86" rx="12" fill="#0f172a" stroke="#334155"/>
      <text x="16" y="34" fill="#2dd4bf" font-size="28" font-weight="700">{files}</text>
      <text x="16" y="62" fill="#94a3b8" font-size="16">files indexed</text>
    </g>
    <g transform="translate(220, 402)">
      <rect width="132" height="86" rx="12" fill="#0f172a" stroke="#334155"/>
      <text x="16" y="34" fill="#60a5fa" font-size="28" font-weight="700">{chunks}</text>
      <text x="16" y="62" fill="#94a3b8" font-size="16">chunks</text>
    </g>
    <g transform="translate(368, 402)">
      <rect width="132" height="86" rx="12" fill="#0f172a" stroke="#334155"/>
      <text x="16" y="34" fill="#fbbf24" font-size="28" font-weight="700">{third_value}</text>
      <text x="16" y="62" fill="#94a3b8" font-size="16">{third_label}</text>
    </g>
    <g transform="translate(516, 402)">
      <rect width="156" height="86" rx="12" fill="#0f172a" stroke="#334155"/>
      <text x="16" y="34" fill="#34d399" font-size="28" font-weight="700">{score}/100</text>
      <text x="16" y="62" fill="#94a3b8" font-size="16">rubric score</text>
    </g>
  </g>

  <g transform="translate(742, 300)" font-family="Segoe UI, Arial, sans-serif">
    <text x="0" y="0" fill="#94a3b8" font-size="16" letter-spacing="2">THE LOOP</text>
    <g transform="translate(0, 28)">
      <rect width="380" height="54" rx="10" fill="#0f172a" stroke="#2dd4bf"/>
      <text x="18" y="34" fill="#e2e8f0" font-size="20">1 · Index the repository</text>
    </g>
    <path d="M190 86 L190 104" stroke="#475569" stroke-width="2"/>
    <g transform="translate(0, 108)">
      <rect width="380" height="54" rx="10" fill="#0f172a" stroke="#60a5fa"/>
      <text x="18" y="34" fill="#e2e8f0" font-size="20">2 · Retrieve evidence ({retrieval})</text>
    </g>
    <path d="M190 166 L190 184" stroke="#475569" stroke-width="2"/>
    <g transform="translate(0, 188)">
      <rect width="380" height="54" rx="10" fill="#0f172a" stroke="#fbbf24"/>
      <text x="18" y="34" fill="#e2e8f0" font-size="20">3 · Draft the post</text>
    </g>
    <path d="M190 246 L190 264" stroke="#475569" stroke-width="2"/>
    <g transform="translate(0, 268)">
      <rect width="380" height="54" rx="10" fill="#0f172a" stroke="#f472b6"/>
      <text x="18" y="34" fill="#e2e8f0" font-size="20">4 · Critique against the rubric</text>
    </g>
    <path d="M190 326 L190 344" stroke="#475569" stroke-width="2"/>
    <g transform="translate(0, 348)">
      <rect width="380" height="54" rx="10" fill="#0f172a" stroke="#34d399"/>
      <text x="18" y="34" fill="#e2e8f0" font-size="20">5 · Revise until it passes</text>
    </g>
  </g>

  <text x="72" y="566" fill="#64748b" font-family="Segoe UI, Arial, sans-serif" font-size="18">{footer}</text>
  <text x="72" y="596" fill="#475569" font-family="Segoe UI, Arial, sans-serif" font-size="16">Human review before publishing · Full trace in reports/run_latest.md</text>
  <rect x="1040" y="548" width="88" height="4" rx="2" fill="url(#accent)"/>
</svg>
"""

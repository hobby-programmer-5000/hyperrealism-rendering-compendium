# Contributors

This compendium was produced through human-directed research and AI-assisted implementation.
Roles are divided explicitly across repository governance, physics implementation, visual audits,
and skill packaging.

## Role Division

| Contributor | GitHub Identity | Responsibilities |
| :--- | :--- | :--- |
| **HobbyProgrammer5000** | `@hobby-programmer-5000` | Research direction, project scoping, RunPod cloud GPU cost and isolation governance, visual audit sign-off across Waves 1 to 5, anti-slop quality gating, skill design decisions, licensing, and repository publication. |
| **Antigravity (Gemini)** | `gemini-code-assist[bot]` (`176961590`) | Primary-source literature synthesis (48 references), WebGL2 GLSL shader authoring, Mitsuba 3 / Taichi CUDA / Blender 4.2 Cycles OptiX simulation and render scripts, iterative defect fixes (`v1` to `v5`), `hyperrealism-rendering` skill CLI implementation, and GitHub Pages portal authoring. |

## Commit Attribution Convention

- Commits led by human direction, portal architecture, or governance use `HobbyProgrammer5000` as
  the primary author and include `Co-authored-by: gemini-code-assist[bot] <176961590+gemini-code-assist[bot]@users.noreply.github.com>`.
- Commits containing bulk shader, physics study, and skill code generation use
  `gemini-code-assist[bot]` as the primary author and include
  `Co-authored-by: HobbyProgrammer5000 <350819703+hobby-programmer-5000@users.noreply.github.com>`.

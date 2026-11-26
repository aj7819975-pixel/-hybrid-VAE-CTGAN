# Frontend File Organization

The frontend is separated by audience:

| Folder | Purpose |
| --- | --- |
| `admin/` | Full CS dashboard and a separate simplified studio page. |
| `user/` | Public user upload and generation page. |
| `shared/` | CSS and JavaScript shared by both pages. |

The web URLs stay simple:

| URL | Served file |
| --- | --- |
| `/` | `admin/index.html` when not in public-deployment mode. |
| `/index.html` | `admin/index.html`. |
| `/hybrid-vae-ctgan` | `admin/studio.html`, with upload and evaluation views only. |
| `/user.html` | `user/user.html`. |
| `/shared/style.css` | `shared/style.css`. |
| `/shared/script.js` | `shared/script.js`. |

# OKKO AI Demo on VoidZero Tooling

## Project info

This demo uses a production-focused toolchain based on VoidZero projects:

- VoidZero: https://voidzero.dev
- Dev server and bundling: Vite via `rolldown-vite` (`"vite": "npm:rolldown-vite"`)
- Test runner: Vitest
- Linting: Oxlint (Oxc)
- TypeScript mode: strict (production defaults)

## Local development

Requirements:

- Node.js 20+
- Bun 1.3+

Run locally:

```sh
cd demo
bun install
bun run dev
```

## Available scripts

- `bun run dev` - start local dev server
- `bun run build` - build production bundle
- `bun run preview` - preview production build locally
- `bun run format` - format project with Oxc formatter
- `bun run format:check` - verify formatting
- `bun run lint` - run Oxlint (warnings treated as errors)
- `bun run lint:fix` - apply Oxlint autofixes
- `bun run typecheck` - strict TypeScript check
- `bun run test` - run tests once
- `bun run test:watch` - run tests in watch mode
- `bun run check` - full production gate (format, lint, typecheck, test, build)

## Tech stack

- React 18
- TypeScript 5
- Vite (`rolldown-vite` 7.x)
- Vitest 3
- Oxc-based React plugin (`@vitejs/plugin-react`)
- Tailwind CSS + shadcn/ui
- Production lint config: `.oxlintrc.json`
- Production formatter config: `.oxfmtrc.json`

## Deployment

Build static assets and deploy the `dist/` directory to any static host:

```sh
bun run build
```

Examples: Vercel, Netlify, Cloudflare Pages, GitHub Pages, or any Nginx-based host.

## Custom domain

Custom domain setup is managed by your hosting provider.  
Point your domain to the deployed app and configure HTTPS in provider settings.

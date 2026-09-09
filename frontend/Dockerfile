# AlphaDesk frontend — development image.
#
# Deliberately the dev server rather than a production build behind nginx. The
# point of running this in a container is to get a working UI without a local
# Node install, and a static build would mean rebuilding the image on every
# edit. The source is bind-mounted, so changes hot-reload.
#
# For deployment, add a second stage: `npm run build` then serve `dist/` from
# nginx. Do not ship this stage — it runs an unminified dev server with source
# maps and no cache headers.

FROM node:22-alpine

WORKDIR /app

# Manifests first so the dependency layer is not invalidated by source edits.
# `npm ci` needs the lockfile; on a repo without one, fall back to `install`.
COPY package.json package-lock.json* ./
RUN if [ -f package-lock.json ]; then npm ci; else npm install; fi

COPY . .

EXPOSE 5173

# --host binds 0.0.0.0. Without it Vite listens on localhost *inside* the
# container, which is not reachable from the host and looks exactly like the
# server failing to start.
CMD ["npm", "run", "dev", "--", "--host", "0.0.0.0"]

# syntax=docker/dockerfile:1
# Build from the repository root: docker build -f apps/web/Dockerfile .

# The output is static files, so build it natively whatever the target platform is.
FROM --platform=$BUILDPLATFORM node:lts-trixie-slim AS build
WORKDIR /src
COPY apps/desktop/package.json apps/desktop/package-lock.json apps/desktop/
RUN npm ci --prefix apps/desktop
COPY package.json ./
COPY apps/desktop apps/desktop
COPY apps/web apps/web
RUN npm run build:web

FROM nginx:stable-alpine
# The entrypoint writes the site configuration and password file as the unprivileged user.
RUN chown -R nginx:nginx /etc/nginx/conf.d /var/cache/nginx /run
COPY --chmod=755 apps/web/nginx/05-access.sh /docker-entrypoint.d/
COPY apps/web/nginx/default.conf.template /etc/nginx/templates/
COPY LICENSE NOTICE /usr/share/doc/voice-studio/
COPY --from=build /src/apps/web/dist /usr/share/nginx/html

ENV ENGINE_ADDR=engine:6868 \
    NGINX_ENTRYPOINT_LOCAL_RESOLVERS=1 \
    NGINX_ENVSUBST_FILTER="^(ENGINE_ADDR|ENGINE_API_KEY|NGINX_LOCAL_RESOLVERS)$"

USER nginx
EXPOSE 8080
# The base image uses SIGQUIT, which waits for the event stream of every open page to end.
STOPSIGNAL SIGTERM
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --start-interval=2s \
    CMD ["curl", "-fsS", "-o", "/dev/null", "http://127.0.0.1:8080/healthz"]

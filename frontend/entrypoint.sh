#!/bin/sh
set -e
if [ -n "$BACKEND_UPSTREAM" ]; then
  export BACKEND_UPSTREAM
  envsubst '$BACKEND_UPSTREAM' < /etc/nginx/conf.d/default.conf.template \
    > /etc/nginx/conf.d/default.conf
fi
exec nginx -g 'daemon off;'

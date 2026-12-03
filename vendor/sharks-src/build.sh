#!/bin/sh
# Rebuilds ../sharks.js from this source: ascii-sharks (MIT) with a faster shark
# rasterizer (changes marked "Speed patch"; verified cell-for-cell identical output).
cd "$(dirname "$0")" && npx --yes esbuild@0.24 index.ts --bundle --format=iife --global-name=Sharks \
  --minify --target=es2019 --outfile=../sharks.js

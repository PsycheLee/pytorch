#!/usr/bin/env bash
set -e

current_branch=$(git rev-parse --abbrev-ref HEAD)

git fetch origin

# 保存当前缓冲区所有变更并生成 commit 信息
git add -A
git commit -m "Auto-save before branch switch at $(date +'%F %T') on ${current_branch}" || true

# 生成日期+dev分支名
branch_name="$(date +%F)-dev"

git checkout -b "$branch_name"
# git merge --no-ff "$current_branch"

git push -u origin "$branch_name"

git checkout "$current_branch"
git reset --hard HEAD~
git branch -D "$branch_name"





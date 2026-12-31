#!/usr/bin/env bash
# Download the seven official Zenodo data files, save them under the standard
# split-ZIP names expected by 7-Zip, and verify their MD5 checksums.
set -euo pipefail

BASE='https://zenodo.org/api/records/23087458/files'
DL='/mnt/e/跌倒检测/02_Data/bathroom_fall/download'
mkdir -p "$DL"
cd "$DL"

if command -v aria2c >/dev/null 2>&1; then
  CONNECTIONS="${ARIA_CONNECTIONS:-16}"
  SPLIT="${ARIA_SPLIT:-16}"
  echo "[工具] 使用 aria2c，支持断点续传（每文件 $CONNECTIONS 个连接）"
  while read -r src dst; do
    if [ "$dst" = "data_release.zip" ]; then
      expected_size=1337975404
    else
      expected_size=2147483648
    fi
    if [ -f "$dst" ] && [ ! -f "$dst.aria2" ]; then
      actual_size="$(stat -c %s "$dst")"
      if [ "$actual_size" -eq "$expected_size" ]; then
        echo ">>> $dst 大小已完整，跳过重复下载"
        continue
      elif [ "$actual_size" -lt "$expected_size" ]; then
        backup="$dst.curl_partial.bak"
        if [ -e "$backup" ]; then
          backup="$backup.$(date +%s)"
        fi
        mv -n -- "$dst" "$backup"
        echo ">>> 发现 curl 留下的部分文件（无 aria2 控制文件），已原样改名为 $backup"
        echo ">>> 该分卷将从头下载；aria2 中断后产生的 .aria2 控制文件仍可正常续传"
      fi
    fi
    echo ">>> 正在下载 $dst"
    aria2c \
      --continue=true \
      --max-connection-per-server="$CONNECTIONS" \
      --split="$SPLIT" \
      --min-split-size=1M \
      --max-tries=10 \
      --retry-wait=10 \
      --auto-file-renaming=false \
      --dir="$DL" \
      --out="$dst" \
      "$BASE/$src/content"
  done <<'EOF'
data_release-003.z01 data_release.z01
data_release-001.z02 data_release.z02
data_release-005.z03 data_release.z03
data_release-007.z04 data_release.z04
data_release-002.z05 data_release.z05
data_release-006.z06 data_release.z06
data_release.zip data_release.zip
EOF
elif command -v curl >/dev/null 2>&1; then
  echo '[工具] 未找到 aria2c，使用 curl 单连接下载并支持断点续传'
  while read -r src dst; do
    echo ">>> 正在下载 $dst"
    curl --fail --location --retry 10 --retry-delay 10 \
      --continue-at - --output "$dst" "$BASE/$src/content"
  done <<'EOF'
data_release-003.z01 data_release.z01
data_release-001.z02 data_release.z02
data_release-005.z03 data_release.z03
data_release-007.z04 data_release.z04
data_release-002.z05 data_release.z05
data_release-006.z06 data_release.z06
data_release.zip data_release.zip
EOF
else
  echo '错误：同时缺少 aria2c 和 curl，无法下载。' >&2
  exit 127
fi

echo '>>> 下载结束，正在核对 MD5'
md5sum -c <<'EOF'
85211776dc1e747013a6f7031b0509a4  data_release.zip
3f31c5a6e1ce0b719f675eda47e21fa1  data_release.z01
c0c25a5cccf50a9f97f1e3c1a0010850  data_release.z02
fcfa80f8b0784d8e888118f401df814b  data_release.z03
4d161149a99a0901b680b3b44478746d  data_release.z04
dc6b01612a5346ee0bf641a28d7b19de  data_release.z05
18753be8a440fa23ee1f13b414c2961d  data_release.z06
EOF

echo '全部 7 个文件存在且 MD5 校验通过。'

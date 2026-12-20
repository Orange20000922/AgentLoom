#!/usr/bin/env bash
# 对 vcpkg bootstrap 做有限重试，以应对 GitHub Releases CDN 偶发的 HTTP 618 瞬时故障。
# 该脚本仅包裹 bootstrap 调用入口，不修改第三方 vcpkg 源码。
set -euo pipefail

usage() {
    printf '用法: %s <VCPKG_ROOT>\n' "$(basename "$0")" >&2
    printf '  <VCPKG_ROOT>  包含 bootstrap-vcpkg.sh 的 vcpkg 源码目录\n' >&2
    exit 2
}

main() {
    [[ $# -eq 1 ]] || usage
    local vcpkg_root="$1"
    local bootstrap_script="$vcpkg_root/bootstrap-vcpkg.sh"
    local vcpkg_bin="$vcpkg_root/vcpkg"

    [[ -f "$bootstrap_script" ]] || {
        printf '未找到 bootstrap 脚本: %s\n' "$bootstrap_script" >&2
        exit 2
    }

    local attempt
    for attempt in 1 2 3 4 5; do
        # 将调用置于 if 条件位，避免 set -e 在 bootstrap 失败时立即终止整个脚本。
        if "$bootstrap_script" -disableMetrics; then
            # 成功判定需同时满足：bootstrap 返回成功、且 vcpkg 可执行文件存在并具备可执行权限。
            if [[ -x "$vcpkg_bin" ]]; then
                printf 'vcpkg bootstrap 在第 %d 次尝试成功: %s\n' "$attempt" "$vcpkg_bin"
                return 0
            fi
            printf 'vcpkg bootstrap 返回成功，但可执行文件缺失或不可执行: %s\n' "$vcpkg_bin" >&2
        else
            printf 'vcpkg bootstrap 第 %d/5 次尝试失败\n' "$attempt" >&2
        fi

        if (( attempt < 5 )); then
            printf '10 秒后重试...\n' >&2
            sleep 10
        fi
    done

    printf 'vcpkg bootstrap 连续 5 次失败，放弃\n' >&2
    return 1
}

main "$@"

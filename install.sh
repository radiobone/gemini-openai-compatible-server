#!/bin/sh
# Install or update with:
#   curl -fsSL https://raw.githubusercontent.com/radiobone/gemini-openai-compatible-server/main/install.sh | sh
set -eu

fail() { printf 'error: %s\n' "$*" >&2; exit 1; }
remote_git() { git "$@" </dev/null; }

usage() {
    printf '%s\n' \
        'Usage: install.sh [--bin-dir DIR]' \
        '' \
        'Install or update gemini-openai-compatible-server from source.' \
        '' \
        'Options:' \
        '  --bin-dir DIR  Install binary into DIR (default: $HOME/.local/bin)' \
        '  -h, --help     Show this help message'
}

digest() {
    if command -v sha256sum >/dev/null; then
        sum=$(sha256sum < "$1") || return 1
    else
        sum=$(shasum -a 256 < "$1") || return 1
    fi
    printf '%s\n' "${sum%% *}"
}

check_rust() {
    if ! command -v cargo >/dev/null || ! command -v rustc >/dev/null; then
        if [ -n "${HOME:-}" ] && [ -x "$HOME/.cargo/bin/cargo" ] && [ -x "$HOME/.cargo/bin/rustc" ]; then
            fail "Rust was found in $HOME/.cargo/bin but is not on PATH. Add $HOME/.cargo/bin to PATH and run this command again."
        fi
        fail "Install Rust 1.89+ (https://rustup.rs) and run this command again."
    fi
    rustc_out=$(rustc --version 2>/dev/null) ||
        fail "Failed to run rustc --version. Reinstall Rust 1.89+ (https://rustup.rs)."
    ver=$(printf '%s\n' "$rustc_out" | awk 'NR==1 { print $2 }')
    case "$ver" in
        [0-9]*.[0-9]*) ;;
        *) fail "Could not determine rustc version from: $rustc_out" ;;
    esac
    ver_clean=${ver%%-*}
    major=${ver_clean%%.*}
    rest=${ver_clean#*.}
    minor=${rest%%.*}
    case "$major" in ''|*[!0-9]*) fail "Could not determine rustc version from: $rustc_out" ;; esac
    case "$minor" in ''|*[!0-9]*) fail "Could not determine rustc version from: $rustc_out" ;; esac
    if [ "$major" -lt 1 ] || { [ "$major" -eq 1 ] && [ "$minor" -lt 89 ]; }; then
        fail "Rust 1.89+ is required (found rustc $ver). Update via 'rustup update' or https://rustup.rs and run again."
    fi
}

check_dest() {
    # The receipt distinguishes our previous install from unrelated commands.
    if [ -e "$receipt" ] || [ -L "$receipt" ]; then
        [ ! -L "$receipt" ] && [ -f "$receipt" ] &&
            [ "$(cut -d ' ' -f 1 < "$receipt" 2>/dev/null || :)" = "$repo" ] ||
            fail "Unexpected receipt at $receipt."
    fi
    if [ -e "$dest" ] || [ -L "$dest" ]; then
        dest_digest=
        if [ ! -L "$dest" ] && [ -f "$dest" ]; then
            dest_digest=$(digest "$dest" 2>/dev/null || :)
        fi
        [ -n "$dest_digest" ] && [ ! -L "$receipt" ] && [ -f "$receipt" ] &&
            [ "$(cat "$receipt" 2>/dev/null || :)" = "$repo $dest_digest" ] ||
            fail "Another or modified file exists at $dest. Move it aside or choose --bin-dir."
    fi
}

cleanup() {
    if [ -n "${work:-}" ]; then rm -rf -- "$work"; fi
}

main() {
    name='gemini-openai-compatible-server'
    repo='radiobone/gemini-openai-compatible-server'
    branch='main'
    dir=
    orig_pwd=$PWD

    while [ "$#" -gt 0 ]; do
        case "$1" in
            --bin-dir)
                [ -n "${2:-}" ] || fail "Missing directory for --bin-dir."
                dir=$2
                shift 2
                ;;
            --bin-dir=*)
                dir=${1#--bin-dir=}
                [ -n "$dir" ] || fail "Missing directory for --bin-dir."
                shift
                ;;
            -h|--help)
                usage
                return 0
                ;;
            *)
                fail "Unknown option $1. See --help."
                ;;
        esac
    done

    check_rust
    command -v sha256sum >/dev/null || command -v shasum >/dev/null ||
        fail "Install sha256sum or shasum and run this command again."

    if [ -z "$dir" ]; then
        [ -n "${HOME:-}" ] || fail "Set HOME or pass --bin-dir."
        dir="$HOME/.local/bin"
    fi
    case "$dir" in /*) ;; *) dir="$orig_pwd/$dir" ;; esac
    mkdir -p -- "$dir" || fail "Cannot create $dir. Try --bin-dir with a writable directory."
    dir=$(CDPATH='' cd -P -- "$dir" && pwd)
    dest="$dir/$name"
    receipt="$dir/.$name.install"

    check_dest

    work=
    trap cleanup EXIT
    trap 'exit 1' HUP INT TERM
    work=$(mktemp -d "$dir/.$name.XXXXXXXX") || fail "Cannot stage files in $dir."

    # Only trust an adjacent checkout when explicitly running an installer file.
    src_dir=
    case "$0" in
        install.sh|*/install.sh)
            root=$(CDPATH='' cd -P -- "$(dirname -- "$0")" && pwd)
            if [ -f "$root/Cargo.toml" ] && [ -f "$root/src/main.rs" ] &&
                grep -Eq "^name[[:space:]]*=[[:space:]]*\"$name\"[[:space:]]*\$" "$root/Cargo.toml"; then
                src_dir=$root
            fi
            ;;
    esac

    if [ -z "$src_dir" ]; then
        command -v git >/dev/null || fail "Install Git and run this command again."
        [ -n "${HOME:-}" ] || fail "Set HOME or run ./install.sh from a local clone."
        url="https://github.com/$repo.git"
        src_dir="$HOME/.local/share/$name"
        case "$src_dir" in /*) ;; *) src_dir="$orig_pwd/$src_dir" ;; esac
        export GIT_TERMINAL_PROMPT=0
        if [ -e "$src_dir" ] || [ -L "$src_dir" ]; then
            [ ! -L "$src_dir" ] && [ -d "$src_dir/.git" ] &&
                [ "$(git -C "$src_dir" config --get remote.origin.url 2>/dev/null || :)" = "$url" ] &&
                [ "$(git -C "$src_dir" symbolic-ref --short HEAD 2>/dev/null || :)" = "$branch" ] ||
                fail "Unexpected checkout at $src_dir. Move it aside or install from your own clone."
            changes=$(git -C "$src_dir" status --porcelain)
            [ -z "$changes" ] || fail "Local changes in $src_dir. Save them before updating."
            printf 'Updating %s\n' "$src_dir"
            remote_git -C "$src_dir" fetch origin "refs/heads/$branch"
            git -C "$src_dir" merge-base --is-ancestor HEAD FETCH_HEAD ||
                fail "Cannot fast-forward $src_dir. Check for local commits."
            git -C "$src_dir" merge --ff-only FETCH_HEAD
        else
            printf 'Downloading %s\n' "$repo"
            mkdir -p -- "$(dirname -- "$src_dir")"
            remote_git clone --depth 1 --branch "$branch" "$url" "$src_dir"
        fi
    fi

    [ -f "$src_dir/Cargo.toml" ] || fail "Missing Cargo.toml in $src_dir."

    if [ -n "${CARGO_TARGET_DIR:-}" ]; then
        case "$CARGO_TARGET_DIR" in
            /*) target_dir=$CARGO_TARGET_DIR ;;
            *) target_dir="$orig_pwd/$CARGO_TARGET_DIR" ;;
        esac
    else
        target_dir="$src_dir/target"
    fi

    printf 'Building %s (release)...\n' "$name"
    cargo build --release --locked --bin "$name" \
        --manifest-path "$src_dir/Cargo.toml" \
        --target-dir "$target_dir" </dev/null

    if [ -n "${CARGO_BUILD_TARGET:-}" ]; then
        built="$target_dir/$CARGO_BUILD_TARGET/release/$name"
    else
        built="$target_dir/release/$name"
    fi
    [ -f "$built" ] && [ -s "$built" ] || fail "Expected built binary at $built."

    cp -- "$built" "$work/new"
    chmod 755 "$work/new"
    installed=$(digest "$work/new")
    printf '%s %s\n' "$repo" "$installed" > "$work/receipt"

    check_dest
    mv -f -- "$work/new" "$dest"
    mv -f -- "$work/receipt" "$receipt"

    rev=$(git -C "$src_dir" rev-parse --short HEAD 2>/dev/null || printf 'source')
    printf 'Installed %s (%s) at %s\n' "$name" "$rev" "$dest"

    resolved=$(command -v "$name" 2>/dev/null || :)
    if [ -z "$resolved" ]; then
        printf 'Add %s to PATH (for example: export PATH="%s:$PATH") or run %s directly.\n' "$dir" "$dir" "$dest"
        cmd_hint=$dest
    elif [ "$resolved" != "$dest" ]; then
        printf 'Note: %s currently resolves to %s instead of %s.\n' "$name" "$resolved" "$dest"
        printf 'Put %s earlier on PATH or run %s directly.\n' "$dir" "$dest"
        cmd_hint=$dest
    else
        cmd_hint=$name
    fi
    printf 'Verify with: %s --help\n' "$cmd_hint"
}

main "$@"

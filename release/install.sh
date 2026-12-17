#!/bin/sh
# Per-user Chatty Suite installer and lifecycle manager. Keep this file usable on its own.
set -eu

install_suite() (
    orig_umask=$(umask)

    tag=chatty-suite-1.0.0
    manifest_sha=04b67cff16520066cb6fa6912bc717f20b530ca3c895f4a8a2e11105244f38b0
    python_version=3.12.12
    suite_commands="chatty text-fetch litkit"

    action=install
    prefix_override=
    bin_dir_override=
    no_modify_path=0
    install_agent_guides=0
    verbose=0

    usage() {
        cat <<'EOF'
Usage: install.sh [ACTION] [OPTIONS]

Actions:
  (default)             Install or upgrade Chatty Suite
  --status, status      Show installation status, versions, paths, and disk use
  --clean, clean        Remove inactive runtimes and report reclaimed space
  --uninstall, uninstall
                        Remove the suite, owned symlinks, and shell PATH entries
                        (preserves ~/.config/chatty and user workspaces)
  -h, --help            Show this help message

Options:
  --prefix DIR          Install private runtimes in DIR
                        (default: $CHATTY_SUITE_HOME or ${XDG_DATA_HOME:-$HOME/.local/share}/chatty-suite)
  --bin-dir DIR         Link commands into DIR (default: $HOME/.local/bin)
  --no-modify-path      Do not edit shell startup files
  --install-agent-guides
                        Install the corpus guide for detected coding agents
  -v, --verbose         Stream full command output during installation
EOF
    }

    while [ "$#" -gt 0 ]; do
        case "$1" in
            --uninstall|uninstall) action=uninstall ;;
            --status|status) action=status ;;
            --clean|clean) action=clean ;;
            --no-modify-path) no_modify_path=1 ;;
            --install-agent-guides) install_agent_guides=1 ;;
            -v|--verbose) verbose=1 ;;
            --prefix)
                shift
                [ "$#" -gt 0 ] || { echo "Error: --prefix requires a directory argument." >&2; exit 2; }
                prefix_override=$1
                ;;
            --prefix=*)
                prefix_override=${1#--prefix=}
                [ -n "$prefix_override" ] || { echo "Error: --prefix requires a directory argument." >&2; exit 2; }
                ;;
            --bin-dir)
                shift
                [ "$#" -gt 0 ] || { echo "Error: --bin-dir requires a directory argument." >&2; exit 2; }
                bin_dir_override=$1
                ;;
            --bin-dir=*)
                bin_dir_override=${1#--bin-dir=}
                [ -n "$bin_dir_override" ] || { echo "Error: --bin-dir requires a directory argument." >&2; exit 2; }
                ;;
            -h|--help|help)
                usage
                exit 0
                ;;
            *)
                echo "Error: Unknown argument: $1" >&2
                usage >&2
                exit 2
                ;;
        esac
        shift
    done

    normalize_path() {
        p=$1
        case "$p" in
            "~") p=$HOME ;;
            "~/"*) p="$HOME/${p#~/}" ;;
        esac
        case "$p" in
            /*) ;;
            *) p="$(pwd)/$p" ;;
        esac
        while [ "$p" != "/" ]; do
            case "$p" in
                */) p=${p%/} ;;
                *) break ;;
            esac
        done
        printf '%s\n' "$p"
    }

    format_kb() {
        awk -v kb="$1" 'BEGIN {
            if (kb >= 1048576) printf "%.2f GB", kb / 1048576;
            else if (kb >= 1024) printf "%.1f MB", kb / 1024;
            else printf "%d KB", kb;
        }'
    }

    escape_dq() {
        printf '%s' "$1" | awk '
            {
                gsub(/\\/, "\\\\");
                gsub(/"/, "\\\"");
                gsub(/\$/, "\\$");
                gsub(/`/, "\\`");
                if (NR > 1) printf "\n";
                printf "%s", $0;
            }
        '
    }

    if [ -n "$prefix_override" ]; then
        root=$(normalize_path "$prefix_override")
    elif [ -n "${CHATTY_SUITE_HOME:-}" ]; then
        root=$(normalize_path "$CHATTY_SUITE_HOME")
    else
        root=$(normalize_path "${XDG_DATA_HOME:-$HOME/.local/share}/chatty-suite")
    fi

    if [ -n "$bin_dir_override" ]; then
        bin_dir=$(normalize_path "$bin_dir_override")
    elif [ -n "${CHATTY_SUITE_BIN_DIR:-}" ]; then
        bin_dir=$(normalize_path "$CHATTY_SUITE_BIN_DIR")
    else
        bin_dir=$(normalize_path "$HOME/.local/bin")
    fi

    os_name=$(uname -s)
    legacy_root="$HOME/Library/Application Support/ChattySuite"
    fish_dir="${XDG_CONFIG_HOME:-$HOME/.config}/fish"
    fish_conf="$fish_dir/conf.d/chatty-suite.fish"

    resolve_current_runtime() {
        if [ -L "$root/current" ]; then
            cur_target=$(readlink "$root/current" || true)
            case "$cur_target" in
                runtimes/suite.*/commands)
                    printf '%s\n' "$root/${cur_target%/commands}"
                    return 0
                    ;;
                "$root"/runtimes/suite.*/commands)
                    printf '%s\n' "${cur_target%/commands}"
                    return 0
                    ;;
            esac
        fi
        return 1
    }

    owned_runtime() {
        [ -d "$1" ] && [ ! -L "$1" ] && {
            [ -f "$1/.chatty-suite-runtime" ] || {
                [ -d "$1/commands" ] && [ -f "$1/pip-report.json" ] &&
                    grep -Eq '^[0-9a-f]{64}$' "$1/manifest.sha256" 2>/dev/null
            }
        }
    }

    owned_home() {
        [ -d "$1" ] && [ ! -L "$1" ] && [ ! -L "$1/runtimes" ] || return 1
        if [ -f "$1/.chatty-suite-home" ] &&
            grep -Fqx 'Chatty Suite v1' "$1/.chatty-suite-home"; then
            return 0
        fi
        for rt in "$1/runtimes"/suite.*; do
            owned_runtime "$rt" && return 0
        done
        return 1
    }

    remove_suite_files() {
        # The prefix and runtimes/ may be shared. Only private suite trees are recursive.
        owned_home "$1" || return 0
        for rt in "$1/runtimes"/suite.*; do
            if owned_runtime "$rt"; then rm -rf "$rt"; fi
        done
        for entry in "$1"/.install.*; do
            if [ ! -L "$entry" ] && [ -f "$entry/.chatty-suite-stage" ]; then rm -rf "$entry"; fi
        done
        for runtime_link in current bin; do
            if [ "$runtime_link" = bin ]; then
                [ "$os_name" = Darwin ] && [ "$1" -ef "$legacy_root" ] || continue
            fi
            [ -L "$1/$runtime_link" ] || continue
            case "$(readlink "$1/$runtime_link")" in
                runtimes/suite.*/commands|"$1"/runtimes/suite.*/commands) rm -f "$1/$runtime_link" ;;
            esac
        done
        if [ -f "$1/install.log" ] && [ ! -L "$1/install.log" ] &&
            IFS= read -r header < "$1/install.log" &&
            printf '%s\n' "$header" | grep -Eq '^=== Chatty Suite (laptop|chatty-suite)-[0-9]+\.[0-9]+\.[0-9]+ install ===$'; then
            rm -f "$1/install.log"
        fi
        if [ ! -L "$1/python" ] && [ -d "$1/python" ]; then
            # uv provisions this private directory for verified suite environments.
            if [ -f "$1/python/.chatty-suite-python" ]; then
                rm -rf "$1/python"
            else
                # Older installers had no marker. Preserve unrelated children.
                for py in "$1/python"/cpython-*-macos-aarch64-none; do
                    [ -d "$py" ] && [ -x "$py/bin/python3" ] && rm -rf "$py"
                done
                for f in .gitignore .lock; do
                    [ ! -f "$1/python/$f" ] || rm -f "$1/python/$f"
                done
                rmdir "$1/python/.temp" "$1/python" 2>/dev/null || :
            fi
        fi
        if [ -f "$1/.chatty-suite-home" ] && grep -Fqx 'Chatty Suite v1' "$1/.chatty-suite-home"; then
            rm -f "$1/.chatty-suite-home"
        fi
        rmdir "$1/runtimes" "$1" 2>/dev/null || :
    }

    is_owned_cmd_link() {
        link=$1
        cmd=$2
        [ -L "$link" ] || return 1
        target=$(readlink "$link" || true)
        case "$target" in
            "$root/current/$cmd") return 0 ;;
            "$root"/runtimes/suite.*/commands/"$cmd") return 0 ;;
            "$root/bin/$cmd") return 0 ;;
            "$legacy_root/bin/$cmd"|"$legacy_root"/runtimes/suite.*/commands/"$cmd") [ "$os_name" = Darwin ] && return 0 ;;
            /*/current/"$cmd")
                # A Linux client can mount the same NFS export at several paths
                # with different device numbers. The locked prefix publishes a
                # fresh cookie so copies of an installation cannot claim its links.
                other=${target%/current/"$cmd"}
                marker=.chatty-suite-coordination/lifecycle
                [ "$os_name" = Linux ] && [ -f "$root/$marker" ] &&
                    [ ! -L "$other/$marker" ] && [ ! -L "$other/.chatty-suite-coordination" ] &&
                    [ -f "$other/$marker" ] && perl -e '
                        my ($root, $other, $marker) = @ARGV;
                        my @a = stat($root); my @b = stat($other);
                        exit 1 unless @a && @b && $a[1] == $b[1];
                        open my $a, "<", "$root/$marker" or exit 1;
                        open my $b, "<", "$other/$marker" or exit 1;
                        my $id = <$a> // "";
                        exit !($id =~ /\AChatty Suite NFS v1 [0-9a-f]{32}\n\z/ && $id eq (<$b> // ""));
                    ' "$root" "$other" "$marker" && return 0
                ;;
        esac
        return 1
    }

    resolve_zdotdir() {
        if [ -x /bin/zsh ]; then
            zout=$(/bin/zsh -c 'print -r -- "${ZDOTDIR:-$HOME}"' 2>/dev/null || true)
            if [ -n "$zout" ]; then
                printf '%s\n' "$zout"
                return 0
            fi
        fi
        printf '%s\n' "${ZDOTDIR:-$HOME}"
    }

    strip_rc_block() {
        rc_file=$1
        [ -f "$rc_file" ] || return 1
        grep -Fqx '# Chatty laptop suite commands' "$rc_file" 2>/dev/null || return 1
        strip_tmp=$(umask 077; mktemp "${TMPDIR:-/tmp}/chatty-rc.XXXXXXXX")
        if awk '
            function flush_pending(i) {
                if (had_blank) {
                    print "";
                    had_blank = 0;
                }
                for (i = 1; i <= n; i++) print buf[i];
                n = 0;
            }
            {
                if (n > 0) {
                    n++;
                    buf[n] = $0;
                    if (n == 2 && $0 !~ /^case ":\$PATH:" in$/) {
                        flush_pending();
                    } else if ($0 == "esac" && n >= 3 && n <= 6) {
                        # Drop managed block and one preceding blank line if present.
                        had_blank = 0;
                        n = 0;
                        removed = 1;
                    } else if (n >= 6) {
                        flush_pending();
                    }
                    next;
                }
                if ($0 == "# Chatty laptop suite commands") {
                    n = 1;
                    buf[1] = $0;
                    next;
                }
                if (had_blank) {
                    print "";
                    had_blank = 0;
                }
                if ($0 == "") {
                    had_blank = 1;
                    next;
                }
                print $0;
            }
            END {
                if (n > 0) {
                    flush_pending();
                } else if (had_blank && !removed) {
                    print "";
                }
                exit(removed ? 0 : 1);
            }
        ' "$rc_file" > "$strip_tmp"; then
            cat "$strip_tmp" > "$rc_file"
            rm -f "$strip_tmp"
            return 0
        fi
        rm -f "$strip_tmp"
        return 1
    }

    # Edit only the four lines generated by this and previous suite installers.
    edit_fish_block() {
        (umask "$orig_umask"; perl - "$fish_conf" "$1" <<'PERL'
use strict;
use warnings;
my ($path, $desired) = @ARGV;
exit 1 if !length($desired) && !-f $path;
open my $fh, '+>>', $path or die "$path: $!";
seek $fh, 0, 0 or die "$path: $!";
local $/;
my $old = <$fh> // '';
my $new = $old;
my $block = qr/^\# Chatty laptop suite commands\nif not contains -- ("[^\n]*") \$PATH\n    set -gx PATH \1 \$PATH\nend(?:\n|\z)/m;
if (!($new =~ s/$block/$desired/)) {
    exit 1 unless length $desired;
    $new .= "\n" if length($new) && $new !~ /\n\z/;
    $new .= $desired;
}
exit 1 if $old eq $new;
truncate $fh, 0 or die "$path: $!";
print {$fh} $new or die "$path: $!";
close $fh or die "$path: $!";
unlink $path or die "$path: $!" unless length($new) || -l $path;
PERL
        )
    }

    update_fish_config() {
        [ "$2" -eq 1 ] || return 0
        [ -d "$fish_dir" ] || [ "$1" -eq 1 ] || return 0
        (umask "$orig_umask"; mkdir -p "$fish_dir/conf.d")
        fish_content="# Chatty laptop suite commands
if not contains -- \"$fish_path_expr\" \$PATH
    set -gx PATH \"$fish_path_expr\" \$PATH
end
"
        if edit_fish_block "$fish_content"; then record_modified_rc "$fish_conf"; fi
    }

    # --- Lifecycle action: --status ---
    if [ "$action" = "status" ]; then
        active_rt=$(resolve_current_runtime || true)
        if [ -z "$active_rt" ] || [ ! -d "$active_rt" ]; then
            echo "Status:    not installed"
            echo "Home:      $root"
            echo "Commands:  $bin_dir"
            if [ "$os_name" = "Darwin" ] && [ "$legacy_root" != "$root" ] && owned_home "$legacy_root"; then
                echo "Legacy:    $legacy_root (will migrate automatically on install)"
            fi
            exit 0
        fi
        installed_tag=unknown
        if [ -f "$active_rt/suite-tag" ]; then
            installed_tag=$(cat "$active_rt/suite-tag")
        fi
        total_rt=0
        inactive_rt=0
        if [ -d "$root/runtimes" ]; then
            for dir in "$root/runtimes"/suite.*; do
                owned_runtime "$dir" || continue
                total_rt=$((total_rt + 1))
                if [ "$dir" != "$active_rt" ]; then
                    inactive_rt=$((inactive_rt + 1))
                fi
            done
        fi
        disk_kb=$(du -sk "$root" 2>/dev/null | awk '{print $1}')
        disk_human=$(format_kb "${disk_kb:-0}")
        echo "Status:    installed"
        echo "Suite tag: $installed_tag"
        echo "Home:      $root"
        echo "Active:    $active_rt"
        echo "Python:    $root/python"
        echo "Commands:  $bin_dir"
        for name in $suite_commands; do
            cmd_ver=unavailable
            if [ -x "$active_rt/commands/$name" ]; then
                cmd_ver=$("$active_rt/commands/$name" --version 2>/dev/null || echo unavailable)
            fi
            if is_owned_cmd_link "$bin_dir/$name" "$name"; then
                link_state="linked"
            elif [ -e "$bin_dir/$name" ] || [ -L "$bin_dir/$name" ]; then
                link_state="unmanaged file at $bin_dir/$name"
            else
                link_state="missing link"
            fi
            printf '  - %-10s %s (%s)\n' "$name" "$cmd_ver" "$link_state"
        done
        echo "Runtimes:  $total_rt total ($inactive_rt inactive)"
        echo "Disk use:  $disk_human"
        if [ -f "$root/install.log" ]; then
            echo "Log file:  $root/install.log"
        fi
        exit 0
    fi

    # An inherited open descriptor holds the kernel lock even after Perl
    # exits. The kernel releases it on process exit, including an interrupted install.
    lock_descriptor() {
        perl -MFcntl=:flock -e '
            unless (flock(STDIN, LOCK_EX | LOCK_NB)) {
                die "Another Chatty Suite operation is in progress at $ARGV[0]. Retry after it finishes.\n" if $!{EWOULDBLOCK} || $!{EAGAIN};
                die "Cannot lock suite home $ARGV[0]: $!. Try a --prefix on a local filesystem.\n";
            }
            my @held = stat(STDIN);
            my @path = stat($ARGV[1]);
            die "Suite home changed. Retry the operation.\n" unless @path && $held[0] == $path[0] && $held[1] == $path[1];
        ' "$1" "$2"
    }

    lock_existing_homes() {
        fs_type=
        if [ "$os_name" = Linux ]; then
            fs_type=$(stat -f -c %T -- "$root" 2>/dev/null || :)
        fi
        case "$fs_type" in
        nfs|nfs4)
            # Keep this private coordination directory across uninstall. Every
            # mount alias and every client opens the same inode on reinstall.
            guard="$root/.chatty-suite-coordination"
            lock_file="$guard/lifecycle"
            if [ "$action" != install ] && [ ! -f "$lock_file" ] && ! owned_home "$root"; then
                echo "No suite files at $root."
                exit 0
            fi
            perl -MFcntl=:DEFAULT,:mode -MFile::Temp=tempdir -e '
                my ($dir, $file, $root) = @ARGV;
                unless (lstat($dir)) {
                    # Publish a complete, identifiable guard, including on concurrent first install.
                    my $stage = tempdir(".chatty-lock.XXXXXXXX", DIR => $root, CLEANUP => 1);
                    open my $new, ">", "$stage/lifecycle" or die $!;
                    chmod 0600, "$stage/lifecycle" or die $!;
                    print {$new} "Chatty Suite NFS v1 ", "0" x 32, "\n" or die $!;
                    close $new or die $!;
                    rename($stage, $dir) or $!{EEXIST} || $!{ENOTEMPTY} or die $!;
                }
                my @d = lstat($dir);
                die "Unsafe suite lock directory: $dir\n"
                    unless @d && S_ISDIR($d[2]) && $d[4] == $> && ($d[2] & 0777) == 0700;
                sysopen(my $lock, $file, O_RDWR|O_NOFOLLOW|O_NONBLOCK)
                    or die "Cannot open suite lock at $file: $!\n";
                my @f = stat($lock);
                die "Unsafe suite lock file: $file\n" unless @f && S_ISREG($f[2])
                    && $f[3] == 1 && $f[4] == $> && ($f[2] & 0777) == 0600;
                my $id = <$lock> // "";
                die "Unrecognized suite lock file: $file\n"
                    unless $id =~ /\AChatty Suite NFS v1 [0-9a-f]{32}\n\z/ && eof($lock);
            ' "$guard" "$lock_file" "$root"
            exec 9<>"$lock_file"
            lock_descriptor "$root" "$lock_file" <&9
            perl -e '
                open my $random, "<", "/dev/urandom" or die $!;
                read($random, my $bytes, 16) == 16 or die "Cannot generate suite lock identity\n";
                print "Chatty Suite NFS v1 ", unpack("H*", $bytes), "\n" or die $!;
            ' >&9
            ;;
        *)
            exec 9<"$root"
            lock_descriptor "$root" "$root" <&9
            ;;
        esac
        if [ "$os_name" = Darwin ] && owned_home "$legacy_root" && ! [ "$root" -ef "$legacy_root" ]; then
            exec 8<"$legacy_root"
            lock_descriptor "$legacy_root" "$legacy_root" <&8
        fi
    }

    temporary_home=0
    default_root=$(normalize_path "${XDG_DATA_HOME:-$HOME/.local/share}/chatty-suite")
    if [ "$action" = clean ] || [ "$action" = uninstall ]; then
        if [ ! -d "$root" ]; then
            if [ "$action" = uninstall ] && [ "$root" = "$default_root" ] && [ "$os_name" = Darwin ] && owned_home "$legacy_root"; then
                (umask 077; mkdir -p "$root")
                temporary_home=1
            else
                echo "No suite files at $root."
                exit 0
            fi
        fi
        lock_existing_homes
    fi

    # --- Lifecycle action: --clean ---
    if [ "$action" = "clean" ]; then
        if ! owned_home "$root"; then
            echo "Nothing to clean at $root."
            exit 0
        fi
        active_rt=$(resolve_current_runtime || true)
        removed_count=0
        reclaimed_kb=0
        for dir in "$root/runtimes"/suite.*; do
            owned_runtime "$dir" || continue
            if [ -n "$active_rt" ] && [ "$dir" = "$active_rt" ]; then
                continue
            fi
            sz=$(du -sk "$dir" 2>/dev/null | awk '{print $1}')
            reclaimed_kb=$((reclaimed_kb + ${sz:-0}))
            rm -rf "$dir"
            removed_count=$((removed_count + 1))
        done
        for stale in "$root"/.install.*; do
            [ ! -L "$stale" ] && [ -f "$stale/.chatty-suite-stage" ] || continue
            sz=$(du -sk "$stale" 2>/dev/null | awk '{print $1}')
            reclaimed_kb=$((reclaimed_kb + ${sz:-0}))
            rm -rf "$stale"
        done
        if [ "$removed_count" -eq 0 ] && [ "$reclaimed_kb" -eq 0 ]; then
            echo "No inactive runtimes to remove."
        else
            echo "Removed $removed_count inactive runtime(s), reclaimed $(format_kb "$reclaimed_kb")."
        fi
        exit 0
    fi

    # --- Lifecycle action: --uninstall ---
    if [ "$action" = "uninstall" ]; then
        if ! owned_home "$root" && { [ "$root" != "$default_root" ] || [ "$os_name" != Darwin ] || ! owned_home "$legacy_root"; }; then
            echo "No suite files to uninstall at $root."
            exit 0
        fi
        removed_links=0
        skipped_links=0
        shared_path=0
        for name in $suite_commands; do
            link="$bin_dir/$name"
            if is_owned_cmd_link "$link" "$name"; then
                rm -f "$link"
                removed_links=$((removed_links + 1))
            elif [ -e "$link" ] || [ -L "$link" ]; then
                echo "Preserved unrelated file: $link"
                skipped_links=$((skipped_links + 1))
                other_link=$(readlink "$link" 2>/dev/null || :)
                case "$other_link" in
                    /*/current/"$name") owned_home "${other_link%/current/"$name"}" && shared_path=1 ;;
                esac
            fi
        done

        zdotdir=$(resolve_zdotdir)
        stripped_rc=""
        for rc in "$zdotdir/.zshrc" "$HOME/.zshrc" "$HOME/.bash_profile" "$HOME/.bash_login" "$HOME/.profile" "$HOME/.bashrc"; do
            [ "$shared_path" = 0 ] || break
            [ -f "$rc" ] || continue
            case "
$stripped_rc
" in
                *"
$rc
"*) continue ;;
            esac
            if strip_rc_block "$rc"; then
                stripped_rc="${stripped_rc:+$stripped_rc
}$rc"
            fi
        done
        if [ "$shared_path" = 0 ] && edit_fish_block ""; then
            stripped_rc="${stripped_rc:+$stripped_rc
}$fish_conf"
        fi

        removed_root=0
        if owned_home "$root"; then
            remove_suite_files "$root"
            removed_root=1
        fi
        removed_legacy=0
        if [ "$os_name" = "Darwin" ] && [ "$root" = "$default_root" ] && [ "$legacy_root" != "$root" ] && owned_home "$legacy_root"; then
            remove_suite_files "$legacy_root"
            removed_legacy=1
        fi

        if [ "$removed_root" -eq 0 ] && [ "$removed_legacy" -eq 0 ] && [ "$removed_links" -eq 0 ] && [ -z "$stripped_rc" ]; then
            echo "Chatty Suite does not appear to be installed at $root."
        else
            echo "Uninstalled Chatty Suite."
            if [ "$removed_root" -eq 1 ]; then
                echo "  Removed suite files from: $root"
            fi
            if [ "$removed_legacy" -eq 1 ]; then
                echo "  Cleaned legacy home:  $legacy_root"
            fi
            if [ "$removed_links" -gt 0 ]; then
                echo "  Removed $removed_links command symlink(s) from $bin_dir"
            fi
            if [ -n "$stripped_rc" ]; then
                echo "  Cleaned shell PATH entries from:"
                printf '%s\n' "$stripped_rc" | while IFS= read -r f; do
                    echo "    - $f"
                done
            fi
        fi
        if [ "${temporary_home:-0}" = 1 ]; then rmdir "$root" 2>/dev/null || :; fi
        echo "Preserved user configuration (~/.config/chatty) and user workspaces (~/Chatty/workspace)."
        exit 0
    fi

    # --- Action: install / upgrade ---

    # Step 1: Pre-flight checks
    echo "[1/5] Checking environment and fetching release manifest ($tag)..."

    arch_name=$(uname -m)
    if [ "$os_name" = "Darwin" ]; then
        translated=$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)
        if [ "$arch_name" != "arm64" ] && [ "$translated" = "1" ]; then
            cat >&2 <<'EOF'
Error: This terminal is running under Rosetta 2 (x86_64 emulation) on Apple Silicon.
Chatty Suite requires a native Apple Silicon (arm64) terminal.

To run natively:
  1. Start a native shell with: arch -arm64 /bin/zsh
  2. Or in Finder, select Terminal.app -> Get Info -> uncheck "Open using Rosetta", then reopen Terminal.
EOF
            exit 1
        fi
        if [ "$arch_name" != "arm64" ] || [ "$(sw_vers -productVersion | cut -d. -f1)" -lt 14 ]; then
            echo 'Chatty Suite requires macOS 14 or later in a native Apple Silicon terminal.' >&2
            exit 1
        fi
        platform_id=macos-arm64
        uv_archive=uv-aarch64-apple-darwin
        uv_sha=5aeca67f2283f75235de40d0bd9c0a5bbc5fce23b6d48b3bf9fa1b2db08382ca
    elif [ "$os_name" = Linux ]; then
        case "$arch_name" in
            x86_64)
                platform_id=linux-x86_64
                uv_archive=uv-x86_64-unknown-linux-gnu
                uv_sha=a7fbaff2b9a271d85c1bdb540941090fd1ce011797b4abeb48e4dcd39c2471d5 ;;
            aarch64)
                platform_id=linux-arm64
                uv_archive=uv-aarch64-unknown-linux-gnu
                uv_sha=0797542018e541a9288855df555c8077eed06f7a47d206362030480e8ecc9f3d ;;
            *) echo "Unsupported Linux architecture: $arch_name (expected x86_64 or aarch64)." >&2; exit 1 ;;
        esac
        if ! getconf GNU_LIBC_VERSION 2>/dev/null | awk '
            $1 == "glibc" { split($2, v, "."); ok = v[1]+0 > 2 || (v[1]+0 == 2 && v[2]+0 >= 34) }
            END { exit !ok }
        '; then
            echo "Chatty Suite requires glibc 2.34 or later on Linux." >&2
            exit 1
        fi
    else
        echo "Unsupported platform: $os_name $arch_name." >&2
        exit 1
    fi

    check_destination() {
        if [ -L "$root/current" ]; then
            case "$(readlink "$root/current")" in
                runtimes/suite.*/commands|"$root"/runtimes/suite.*/commands) ;;
                *)
                    echo "Cannot activate the suite: $root/current already exists and is not its runtime link." >&2
                    return 1
                    ;;
            esac
        elif [ -e "$root/current" ]; then
            echo "Cannot activate the suite: $root/current already exists and is not its runtime link." >&2
            return 1
        fi
        if [ -e "$bin_dir" ] && [ ! -d "$bin_dir" ]; then
            echo "Cannot link commands: $bin_dir already exists and is not a directory." >&2
            return 1
        fi
        for name in $suite_commands; do
            link="$bin_dir/$name"
            if [ -L "$link" ]; then
                if ! is_owned_cmd_link "$link" "$name"; then
                    echo "Cannot link $name: $link already exists and is not managed by Chatty Suite." >&2
                    return 1
                fi
            elif [ -e "$link" ]; then
                echo "Cannot link $name: $link already exists and is not managed by Chatty Suite." >&2
                return 1
            fi
        done
        return 0
    }

    check_disk_space() {
        min_disk_kb=${CHATTY_SUITE_MIN_DISK_KB:-3145728}
        probe_dir=$root
        while [ ! -d "$probe_dir" ]; do
            parent=$(dirname "$probe_dir")
            [ "$parent" = "$probe_dir" ] && break
            probe_dir=$parent
        done
        avail_kb=$(df -Pk "$probe_dir" 2>/dev/null | awk 'NR==2 {print $4}')
        case "$avail_kb" in
            ''|*[!0-9]*) return 0 ;;
        esac
        if [ "$avail_kb" -lt "$min_disk_kb" ]; then
            avail_human=$(format_kb "$avail_kb")
            req_human=$(format_kb "$min_disk_kb")
            echo "Error: Insufficient free disk space at $probe_dir ($avail_human available; at least $req_human required)." >&2
            echo "Tip: Free disk space or remove older runtimes with: install.sh --clean" >&2
            exit 1
        fi
    }

    check_destination

    (umask "$orig_umask"; mkdir -p "$(dirname "$root")")
    (umask 077; mkdir -p "$root")
    lock_existing_homes
    check_destination
    prev_runtime=$(resolve_current_runtime || true)
    need_disk_check=1
    if [ -n "$prev_runtime" ] && [ -f "$prev_runtime/manifest.sha256" ] &&
        [ "$(cat "$prev_runtime/manifest.sha256")" = "$manifest_sha" ]; then
        need_disk_check=0
    fi
    if [ "$need_disk_check" -eq 1 ]; then
        check_disk_space
    fi

    umask 077
    for reserved in "$root" "$root/runtimes" "$root/python" "$root/install.log" "$root/.chatty-suite-home"; do
        [ ! -L "$reserved" ] || { echo "Cannot install through a symbolic link: $reserved" >&2; exit 1; }
    done
    if ! owned_home "$root"; then
        for reserved in "$root/.chatty-suite-home" "$root/install.log" "$root/python"; do
            [ ! -e "$reserved" ] || { echo "Existing unrelated install path: $reserved" >&2; exit 1; }
        done
    fi
    mkdir -p "$root/runtimes"
    if [ ! -d "$root/python" ]; then
        mkdir "$root/python"
        : > "$root/python/.chatty-suite-python"
    fi
    printf '%s\n' 'Chatty Suite v1' > "$root/.chatty-suite-home"
    log_file="$root/install.log"
    printf '=== Chatty Suite %s install ===\n' "$tag" > "$log_file"
    tmp=$(mktemp -d "$root/.install.XXXXXXXX")
    : > "$tmp/.chatty-suite-stage"
    candidate=
    install_succeeded=0

    cleanup() {
        exit_rc=$?
        if [ -n "${tmp:-}" ] && [ -d "$tmp" ]; then
            rm -rf "$tmp"
        fi
        if [ -n "${candidate:-}" ] && [ -d "$candidate" ]; then
            rm -rf "$candidate"
        fi
        if [ "$exit_rc" -ne 0 ] && [ "$install_succeeded" -eq 0 ] &&
            [ -n "${log_file:-}" ] && [ -s "$log_file" ] && [ "$verbose" -eq 0 ]; then
            echo "--- Last 30 lines of install log ($log_file) ---" >&2
            tail -n 30 "$log_file" >&2
            echo "--- Full install log: $log_file ---" >&2
        fi
        exit "$exit_rc"
    }
    trap cleanup EXIT
    trap 'exit 1' HUP INT TERM
    invocation_dir=$(pwd -P)
    cd "$tmp"

    run_logged() {
        if [ "$verbose" -eq 1 ]; then
            status_file="$tmp/cmd.status"
            rm -f "$status_file"
            (
                set +e
                "$@" 2>&1
                printf '%s\n' "$?" > "$status_file"
            ) | tee -a "$log_file"
            cmd_rc=$(cat "$status_file" 2>/dev/null || echo 1)
            return "$cmd_rc"
        else
            "$@" >> "$log_file" 2>&1
        fi
    }

    fetch() {
        fetch_url=$1
        fetch_dest=$2
        fetch_sha=$3
        printf 'Downloading %s\n' "$fetch_url" >> "$log_file"
        if ! run_logged curl --proto '=https' --fail --silent --show-error --location --retry 3 --output "$fetch_dest" "$fetch_url"; then
            cat >&2 <<EOF
Error: Failed to download $fetch_url
If you are on an institutional or corporate network, check your proxy and TLS CA settings:
  export HTTPS_PROXY="http://proxy.example:8080"
  export CURL_CA_BUNDLE="/path/to/institutional-ca.pem"
EOF
            return 1
        fi
        if [ "$os_name" = Linux ]; then
            printf '%s  %s\n' "$fetch_sha" "$fetch_dest" | run_logged sha256sum -c -
        else
            printf '%s  %s\n' "$fetch_sha" "$fetch_dest" | run_logged shasum -a 256 -c -
        fi
    }

    field() {
        field_python="$1/bin/python"
        shift
        "$field_python" -I -c '
import json, sys
with open("manifest.json", encoding="utf-8") as stream:
    value = json.load(stream)
for key in sys.argv[1:]:
    value = value[key]
if not isinstance(value, str):
    sys.exit("Expected a string in the suite manifest")
print(value)
' "$@"
    }

    fetch "https://github.com/lanl/chatty/releases/download/$tag/manifest.json" manifest.json "$manifest_sha"

    healthy() {
        "$1/bin/python" -I -m pip --isolated check &&
            "$1/bin/python" -I -c 'from torch import tensor; from faiss import IndexFlatIP; import litkit.cli' || return 1
        for name in $suite_commands; do
            version=$("$1/commands/$name" --version) || return 1
            [ "${version##* }" = "$(field "$1" projects "$name" version)" ] || return 1
        done
    }

    reused_runtime=0
    active_runtime=$prev_runtime
    if [ -n "$prev_runtime" ] && [ -f "$prev_runtime/manifest.sha256" ] &&
        [ "$(cat "$prev_runtime/manifest.sha256")" = "$manifest_sha" ] &&
        run_logged healthy "$prev_runtime"; then
        reused_runtime=1
        echo "[2/5] Private Python ($python_version) is already set up."
    else
        check_disk_space
        echo "[2/5] Setting up private Python ($python_version)..."
        fetch "https://github.com/astral-sh/uv/releases/download/0.13.9/$uv_archive.tar.gz" uv.tar.gz "$uv_sha"
        run_logged tar -xzf uv.tar.gz "$uv_archive/uv"
        candidate=$(mktemp -d "$root/runtimes/suite.XXXXXXXX")
        export UV_PYTHON_INSTALL_DIR="$root/python"
        # uv optionally runs install_name_tool for extension builds. On a stock Mac
        # that executable is a shim that opens the Xcode installation dialog.
        run_uv_venv() {
            PATH="$tmp/$uv_archive" "./$uv_archive/uv" venv --quiet \
                --no-config --no-project --managed-python --python "$python_version" "$candidate"
        }
        run_logged run_uv_venv
        : > "$candidate/.chatty-suite-runtime"
    fi
    # The digest is checked before provisioning. Parse with the private Python on every OS.
    parser_runtime=${candidate:-$prev_runtime}
    if [ "$(field "$parser_runtime" tag)" != "$tag" ] || [ "$(field "$parser_runtime" python)" != "$python_version" ]; then
        echo "Unexpected suite tag or Python version in the release manifest." >&2
        exit 1
    fi
    lock_url=$(field "$parser_runtime" platforms "$platform_id" requirements url)
    lock_sha=$(field "$parser_runtime" platforms "$platform_id" requirements sha256)
    fetch "$lock_url" requirements.txt "$lock_sha"
    if [ "$reused_runtime" -eq 1 ]; then
        echo "[3/5] Verified suite packages are already installed."
        echo "[4/5] Verifying commands and runtime housekeeping..."
        if [ ! -f "$prev_runtime/suite-tag" ]; then
            printf '%s\n' "$tag" > "$prev_runtime/suite-tag"
        fi
    else
        py="$candidate/bin/python"
        run_logged "$py" -I -m ensurepip

        echo "[3/5] Installing verified suite packages (chatty, text-fetch, litkit)..."
        run_logged "$py" -I -m pip --isolated --disable-pip-version-check install --no-index --only-binary=:all: --require-hashes \
            --report "$candidate/pip-report.json" -r requirements.txt

        echo "[4/5] Verifying runtime health and activating commands..."
        mkdir "$candidate/commands"
        for name in $suite_commands; do
            ln -s "../bin/$name" "$candidate/commands/$name"
        done
        run_logged healthy "$candidate"
        printf '%s\n' "$manifest_sha" > "$candidate/manifest.sha256"
        printf '%s\n' "$tag" > "$candidate/suite-tag"
        candidate_name=$(basename "$candidate")
        ln -s "runtimes/$candidate_name/commands" next
        # Replace the link atomically. Keep cleanup armed until the switch succeeds.
        check_destination
        trap '' HUP INT TERM
        "$py" -I -c 'import os, sys; os.replace("next", sys.argv[1])' "$root/current" </dev/null
        active_runtime=$candidate
        candidate=
        trap 'exit 1' HUP INT TERM
    fi

    # Link chatty, text-fetch, and litkit into $bin_dir atomically (under normal umask).
    (umask "$orig_umask"; mkdir -p "$bin_dir")
    for name in $suite_commands; do
        link_tmp="$bin_dir/.chatty-suite-$name.$$"
        rm -f "$link_tmp"
        (umask "$orig_umask"; ln -s "$root/current/$name" "$link_tmp")
        mv -f "$link_tmp" "$bin_dir/$name"
    done

    # Auto-prune stale runtimes: retain active + at most 1 previous runtime.
    pruned_count=0
    keep_prev=
    if [ -n "$prev_runtime" ] && [ "$prev_runtime" != "$active_runtime" ] && [ -d "$prev_runtime" ]; then
        keep_prev=$prev_runtime
    else
        # Pick the newest remaining runtime (if any) as the 1 retained previous runtime.
        keep_prev=$(ls -1dt "$root/runtimes"/suite.* 2>/dev/null | while IFS= read -r d; do
            owned_runtime "$d" || continue
            if [ "$d" != "$active_runtime" ]; then
                printf '%s\n' "$d"
                break
            fi
        done || true)
    fi
    for dir in "$root/runtimes"/suite.*; do
        owned_runtime "$dir" || continue
        if [ "$dir" != "$active_runtime" ] && [ "$dir" != "$keep_prev" ]; then
            rm -rf "$dir"
            pruned_count=$((pruned_count + 1))
        fi
    done

    # Migrate legacy ~/Library/Application Support/ChattySuite after new runtime is active.
    migrated_legacy=0
    if [ "$os_name" = "Darwin" ] && [ "$legacy_root" != "$root" ] && ! [ "$legacy_root" -ef "$root" ] && owned_home "$legacy_root"; then
        remove_suite_files "$legacy_root"
        migrated_legacy=1
    fi

    # Step 5: Shell PATH configuration
    echo "[5/5] Configuring shell PATH..."

    case ":$PATH:" in
        *":$bin_dir:"*|*":$bin_dir/:"*) path_has_bin=1 ;;
        *) path_has_bin=0 ;;
    esac

    if [ "$bin_dir" = "$HOME/.local/bin" ]; then
        rc_path_expr='$HOME/.local/bin'
        fish_path_expr='$HOME/.local/bin'
    else
        rc_path_expr=$(escape_dq "$bin_dir")
        fish_path_expr=$rc_path_expr
    fi

    write_rc_block() {
        cat <<EOF
# Chatty laptop suite commands
case ":\$PATH:" in
    *":$rc_path_expr:"*) ;;
    *) export PATH="$rc_path_expr:\$PATH" ;;
esac
EOF
    }

    expected_rc_line="    *\":$rc_path_expr:\"*) ;;"
    modified_rc_files=""
    record_modified_rc() {
        case "
$modified_rc_files
" in
            *"
$1
"*) ;;
            *) modified_rc_files="${modified_rc_files:+$modified_rc_files
}$1" ;;
        esac
    }

    update_rc_file() {
        rc_file=$1
        allow_create=$2
        need_add=$3

        if [ ! -f "$rc_file" ]; then
            if [ "$allow_create" -eq 0 ] || [ "$need_add" -eq 0 ]; then
                return 0
            fi
            (umask "$orig_umask"; mkdir -p "$(dirname "$rc_file")")
            (umask "$orig_umask"; write_rc_block > "$rc_file")
            record_modified_rc "$rc_file"
            return 0
        fi

        has_block=0
        if grep -Fqx '# Chatty laptop suite commands' "$rc_file" 2>/dev/null; then
            has_block=1
        fi
        has_legacy=0
        if grep -Fq 'Library/Application Support/ChattySuite/bin' "$rc_file" 2>/dev/null; then
            has_legacy=1
        fi
        has_expected=0
        if [ "$has_block" -eq 1 ] && [ "$has_legacy" -eq 0 ] &&
            grep -Fqx "$expected_rc_line" "$rc_file" 2>/dev/null; then
            has_expected=1
        fi

        if [ "$need_add" -eq 1 ] && [ "$has_expected" -eq 1 ]; then
            return 0
        fi
        if [ "$need_add" -eq 0 ] && [ "$has_legacy" -eq 0 ]; then
            return 0
        fi

        changed=0
        if [ "$has_block" -eq 1 ]; then
            if strip_rc_block "$rc_file"; then
                changed=1
            fi
        fi
        if [ "$need_add" -eq 1 ]; then
            if [ -s "$rc_file" ]; then
                printf '\n' >> "$rc_file"
            fi
            write_rc_block >> "$rc_file"
            changed=1
        fi
        if [ "$changed" -eq 1 ]; then
            record_modified_rc "$rc_file"
        fi
    }

    if [ "$no_modify_path" -eq 0 ]; then
        need_path=1
        if [ "$path_has_bin" -eq 1 ]; then
            need_path=0
        fi
        login_shell=$(basename "${SHELL:-}")
        zdotdir=$(resolve_zdotdir)

        zsh_create=0
        [ "$login_shell" = "zsh" ] && zsh_create=1
        update_rc_file "$zdotdir/.zshrc" "$zsh_create" "$need_path"
        if [ "$zdotdir" != "$HOME" ] && [ -f "$HOME/.zshrc" ]; then
            update_rc_file "$HOME/.zshrc" 0 0
        fi

        bash_create=0
        [ "$login_shell" = "bash" ] && bash_create=1
        found_bash_profile=0
        for name in .bash_profile .bash_login .profile; do
            if [ -f "$HOME/$name" ]; then
                if [ "$found_bash_profile" -eq 0 ]; then
                    found_bash_profile=1
                    update_rc_file "$HOME/$name" 0 "$need_path"
                else
                    update_rc_file "$HOME/$name" 0 0
                fi
            fi
        done
        if [ "$found_bash_profile" -eq 0 ] && [ "$bash_create" -eq 1 ]; then
            update_rc_file "$HOME/.bash_profile" 1 "$need_path"
        fi
        update_rc_file "$HOME/.bashrc" "$bash_create" "$need_path"

        fish_create=0
        [ "$login_shell" = "fish" ] && fish_create=1
        update_fish_config "$fish_create" "$need_path"

        case "$login_shell" in
            zsh|bash|fish) ;;
            *) update_rc_file "$HOME/.profile" 1 "$need_path" ;;
        esac
    fi

    # Collect installed tool versions for the completion summary.
    chatty_ver=$("$active_runtime/commands/chatty" --version)
    text_fetch_ver=$("$active_runtime/commands/text-fetch" --version)
    litkit_ver=$("$active_runtime/commands/litkit" --version)

    install_succeeded=1

    echo ""
    if [ "$reused_runtime" -eq 1 ]; then
        echo "Using installed $tag."
    else
        echo "Installed $tag."
    fi
    echo "  Versions:  $chatty_ver | $text_fetch_ver | $litkit_ver"
    echo "  Commands:  $bin_dir/{chatty,text-fetch,litkit}"
    echo "  Runtime:   $root"
    echo "  Log:       $log_file"
    if [ "$migrated_legacy" -eq 1 ]; then
        echo "  Migrated:  Cleaned legacy install at $legacy_root"
    fi
    if [ "$pruned_count" -gt 0 ]; then
        echo "  Pruned:    Removed $pruned_count older runtime(s)"
    fi
    if [ "$no_modify_path" -eq 1 ]; then
        echo "  Shell rc:  Not modified (--no-modify-path)"
    elif [ -n "$modified_rc_files" ]; then
        echo "  Shell rc:  Updated:"
        printf '%s\n' "$modified_rc_files" | while IFS= read -r f; do
            echo "    - $f"
        done
    fi
    echo ""
    if [ "$path_has_bin" -eq 1 ]; then
        echo "$bin_dir is already on your PATH — commands are ready to use now."
    else
        echo "To use the commands in this terminal right now, run:"
        if [ "$(basename "${SHELL:-}")" = "fish" ]; then
            echo "  set -gx PATH \"$fish_path_expr\" \$PATH"
        else
            echo "  export PATH=\"$rc_path_expr:\$PATH\""
        fi
        if [ "$no_modify_path" -eq 0 ]; then
            echo "Or open a new terminal to use the installed commands."
        fi
    fi

    offer_agent_guide() (
        guide_dir="$2/chatty-corpus"
        guide="$guide_dir/SKILL.md"
        if [ -e "$guide" ] || [ -L "$guide" ]; then
            echo "$1: keeping existing $guide"
        elif [ "$install_agent_guides" -eq 0 ]; then
            echo "To install the Chatty corpus guide for $1 at $guide, rerun with --install-agent-guides."
        else
            mkdir -p "$guide_dir"
            staged_guide=$(mktemp "$guide_dir/.SKILL.XXXXXXXX")
            trap 'rm -f "$staged_guide"' EXIT
            "$active_runtime/commands/chatty" skill > "$staged_guide"
            # Publish the complete guide without replacing a concurrently created file.
            perl -e 'link($ARGV[0], $ARGV[1]) or die "Cannot install $ARGV[1]: $!\n"' "$staged_guide" "$guide"
            echo "Installed the Chatty corpus guide for $1 at $guide"
        fi
    )

    # Agent configuration and PATH entries can be relative to the caller's directory.
    cd "$invocation_dir"
    claude_dir=$(normalize_path "${CLAUDE_CONFIG_DIR:-"$HOME/.claude"}")
    if [ -d "$claude_dir" ] || command -v claude >/dev/null 2>&1; then
        offer_agent_guide "Claude Code" "$claude_dir/skills"
    fi
    if [ -d "${CODEX_HOME:-"$HOME/.codex"}" ] || command -v codex >/dev/null 2>&1 ||
        [ -d "$HOME/.gemini" ] || command -v gemini >/dev/null 2>&1; then
        offer_agent_guide "Codex / Gemini CLI" "$HOME/.agents/skills"
    fi
    echo
    echo "Find your first passage offline:"
    echo "  chatty corpus create demo --example"
    echo "  chatty retrieve '\"Black Beauties\"' --corpus demo --mode exact"
    echo "Open sources/gosling-los-alamos-excerpt.pdf in the printed corpus directory."
    echo "On physical page 26, look for the kitchen caption about hotplates."
    echo "If the name demo is already in use, reuse your example or choose a new name in both commands."
    echo "Quickstart: https://github.com/lanl/chatty/blob/$tag/docs/laptop-quickstart.md"
)

install_suite "$@"

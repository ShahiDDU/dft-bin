# ============================================================================
# Logging helper — sourced by every step script.
# Appends timestamped commands + results to COMMANDS_LOG.md continuously.
# ============================================================================

LOGFILE="$(dirname "${BASH_SOURCE[0]}")/COMMANDS_LOG.md"

# Print + log a header for a new step
log_header() {
    local title="$1"
    {
        echo ""
        echo "## $(date '+%Y-%m-%d %H:%M:%S')  —  $title"
        echo ""
    } >> "$LOGFILE"
}

# Print + log a command before executing it (does NOT execute)
log_cmd() {
    local cmd="$*"
    echo ">> $cmd"
    {
        echo "\`\`\`bash"
        echo "$cmd"
        echo "\`\`\`"
    } >> "$LOGFILE"
}

# Print + log AND execute a command
run_logged() {
    local cmd="$*"
    echo ">> $cmd"
    {
        echo "\`\`\`bash"
        echo "$cmd"
        echo "\`\`\`"
    } >> "$LOGFILE"
    eval "$cmd"
}

# Append a free-text note to the log
log_note() {
    echo "$*" >> "$LOGFILE"
    echo "" >> "$LOGFILE"
}

# Append a code block (raw, without backticks) to the log
log_block() {
    {
        echo "\`\`\`"
        echo "$*"
        echo "\`\`\`"
        echo ""
    } >> "$LOGFILE"
}

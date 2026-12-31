args <- commandArgs(trailingOnly=TRUE)
n <- as.integer(args[2])
m <- file.size(args[1]) / 16
f <- file(args[1], "rb")
p <- readBin(f, "double", n=m)
delta <- readBin(f, "double", n=m)
close(f)
prior <- max(0, sum(delta))
integrate_evsi <- function() {
    gains <- vapply(0:n, function(k) sum(delta * dbinom(k, n, p)), numeric(1))
    (sum(pmax(0, gains)) - prior) / m
}
if (args[3] == "recurrence") {
    groups <- lapply(list(p <= .5, p > .5), function(ix) {
        q <- pmax(p[ix], 1 - p[ix])
        list(q=q, odds=pmin(p[ix], 1-p[ix])/q, d=delta[ix])
    })
    integrate_evsi <- function() {
        gains <- numeric(n+1)
        choose_n <- cumprod((n+1-seq_len(n))/seq_len(n))
        for (side in 1:2) {
            x <- groups[[side]]
            order <- if (side==1) 1:(n+1) else (n+1):1
            w <- x$d * x$q^n
            gains[order[1]] <- gains[order[1]] + sum(w)
            for (k in 1:n) {
                w <- w * x$odds
                gains[order[k+1]] <- gains[order[k+1]] + choose_n[k]*sum(w)
            }
        }
        (sum(pmax(0,gains))-prior)/m
    }
}
for (i in seq_len(11)) {
    start <- proc.time()[["elapsed"]]
    value <- integrate_evsi()
    ns <- (proc.time()[["elapsed"]] - start) * 1e9
    if (i > 2) cat(sprintf("%.0f %.17e\n", ns, value))
}

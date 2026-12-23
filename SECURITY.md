# Security

## Reporting a vulnerability

Please report it privately through GitHub: on the repository's Security tab, choose "Report a
vulnerability". Don't open a public issue for it.

## What the server is for

breakaway's server is for one person on their own Mac. By default it listens on 127.0.0.1 and
answers only clients that address it as localhost, 127.0.0.1 or ::1, so a web page can't reach it by
another name. It reads JSON bodies only, up to 32 MB.

To use it from another machine, set a key with `--api-key` or `BREAKAWAY_API_KEY` and pass `--host`.
The server refuses to listen beyond this machine without one. Clients then send the key in
`x-api-key` or `Authorization: Bearer`. The connection is plain HTTP, so use it only on a network
you trust, or behind a proxy that adds TLS.

## What it keeps on disk

breakaway saves Claude Code's tool descriptions in `~/.breakaway/tools.cache` and, on 16, 24 and 32 GB Macs,
paused conversations in `~/.breakaway/park`. A server started with `--slots 1` saves those on any Mac. Neither
is encrypted. Other normal user accounts on the Mac can't open them. The README says how long they stay and
how to turn them off.

## In scope

- A way to use the server without the key when one is set, or from a web page when none is set.
- A request that reads or writes files, runs code, or reaches other hosts.
- A crash or hang that stops the server from serving later requests.

## Not in scope

- Slow or expensive requests from a client that is allowed to use the server. Long prompts and long
  replies are what it is for.
- What the model says.
- Anything that needs local access to your Mac already.

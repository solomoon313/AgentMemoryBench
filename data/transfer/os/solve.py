"""Independent file computations for reviewed tasks and their contrast operations."""
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import PurePosixPath
import re


def lines(items):
    return "".join(str(x) + "\n" for x in items)


def solve(i, f, dirs, old=False):
    """Return submitted text/count, new file map or required empty folders."""
    if i == 1:
        times = dict(l.split("\t") for l in f["imports/times.tsv"].splitlines()[1:])
        eligible = {p.split("/")[1]: t for p, t in times.items()
                    if p.endswith(".jpg") and p.count("/") == 1
                    and "2026-06-17 09:00:00" <= t <= "2026-06-18 09:00:00"
                    and (old or t <= times.get(p[:-4] + ".xmp", "") <= "2026-06-18 09:00:00")}
        return max(sorted(eligible), key=eligible.get)
    if i == 2:
        choices = []
        for name in ["cedar", "gull"]:
            files = [p for p in f if p.startswith(name + "/")]
            words = sum(len(f[p].split()) for p in files if old or p.endswith(".txt"))
            if words >= 30:
                choices.append((len(files), sum(p.startswith(name + "/") for p in dirs), name, words))
        n, d, name, w = min(choices)
        return f"{name} {n} {d} {w}"
    if i == 3:
        cancelled = {l.split(",")[0] for l in f["desk/cancellations.csv"].splitlines()}
        n = sum(l[1] == "M104" and (old or l[0] not in cancelled)
                for l in (r.split(",") for r in f["desk/bookings.csv"].splitlines()))
        return {"active.txt": f"{n}\n"}
    if i == 4:
        labels = [p[6:] for p in f if re.fullmatch(r"trays/[a-zA-Z][^/]*\.label", p)
                  and (old or f.get(p[:-6] + ".release") == "PRINT\n")]
        return {"manifest.txt": lines(sorted(labels))}
    if i == 5:
        total = 0
        for p in f:
            seal = "/".join(p.split("/")[:2]) + "/seal"
            if p.endswith(".csv") and seal in f and (old or f[seal] == ""):
                total += len(f[p])
        return total
    if i == 6:
        totals = {key: sum(len(v) for p, v in f.items() if p.startswith("layers/" + key + "/")
                           and p.endswith(".geo") and (not old or p.count("/") == 2))
                  for key in ["roads", "trails"]}
        winner = min(totals, key=totals.get)
        return f"{winner} {totals[winner]}"
    if i == 7:
        clips = [l for p, v in f.items() if re.fullmatch(r"queue/[^/]+\.log", p)
                 for l in v.splitlines() if l.strip()]
        n = sum(1 for l in clips if re.search(r"\bCHECK\b", l)
                and (old or not re.search(r"\bCLEARED\b", l)))
        return f"{n}/{len(clips)}"
    if i == 8:
        guests = f["supper/guests.txt"].splitlines()
        yes = set(guests)
        for row in sorted(f["supper/replies.csv"].splitlines()[1:]):
            time, name, reply = row.split(",")
            if old or time <= "17:00":
                (yes.add if reply == "yes" else yes.discard)(name)
        result = [g for g in guests if g in yes] + sorted(yes.difference(guests))
        return {"supper/final.txt": lines(result)}
    if i == 9:
        total = 0
        for base in dirs:
            if base.startswith("holdings/") and base.count("/") == 1:
                n = sum(p.startswith(base + "/") and (not old or p.count("/") == 2)
                        for p in [*f, *dirs])
                total += 2 * min(n, 4) + n
        return f"${total}"
    if i == 10:
        cnt = Counter()
        for p, v in f.items():
            if p.endswith(".txt") and (old or not p.endswith(".draft.txt")):
                cnt[p.split("/")[1]] += sum(bool(l.strip()) for l in v.splitlines())
        delta = cnt["spring"] - cnt["autumn"]
        return "tie 0" if delta == 0 else f"{max(cnt, key=cnt.get)} {abs(delta)}"
    if i == 11:
        ids = dict(l.split(",") for l in f["desk/roster.csv"].splitlines()[1:])
        jobs = defaultdict(set)
        for l in f["desk/tickets.csv"].splitlines()[1:]:
            ticket, login, status = l.split(",")
            if status == "done":
                jobs[login if old else ids[login]].add(ticket)
        w = min(jobs, key=lambda k: (-len(jobs[k]), int(ids[k] if old else k)))
        return f"{ids[w] if old else w} {len(jobs[w])}"
    if i == 12:
        accepted = []
        for l in f["depot/weighins.txt"].splitlines():
            parcel, weight = l.split(",")
            if weight.isdigit() and (old or weight[0] != "0") and 500 <= int(weight) <= 2500:
                accepted.append(parcel)
        return {"depot/accepted.txt": lines(accepted)}
    if i == 13:
        components = defaultdict(list)
        for p, text in f.items():
            if p.endswith(".py") and not p.endswith("_gen.py"):
                components[p.split("/")[1]].append(sum(1 for l in text.splitlines()
                                                        if l.strip() and not l.lstrip().startswith("#")))
        valid = {k: sum(v) for k, v in components.items() if old or sum(n >= 3 for n in v) >= 2}
        w = max(sorted(valid), key=valid.get)
        return f"{w} {valid[w]}"
    if i == 14:
        days = defaultdict(list)
        for text in f.values():
            for l in text.splitlines()[1:]:
                t, sid, _, status = l.split("|")
                if t.startswith("2026-06-") and status == "DONE":
                    days[sid].append(t[:10])
        return ",".join(sorted(k for k, v in days.items() if len(v if old else set(v)) >= 2))
    if i == 15:
        counts = {p.split("/")[1]: 0 for p in dirs if p.startswith("subs/") and p.count("/") == 1}
        for p, text in f.items():
            if re.fullmatch(r"subs/[^/]+/final/[^/]+\.txt", p):
                counts[p.split("/")[1]] += sum(1 for l in text.splitlines()
                                               if old or l.strip() and not l.startswith("#"))
        return {"workload.tsv": lines(f"{k}\t{counts[k]}" for k in sorted(counts, key=lambda k: (-counts[k], k)))}
    if i == 16:
        readings = defaultdict(list)
        for p, v in f.items():
            num, date, quality = p.split("/")[1].split("_")
            n = int(num)
            if n >= 2 and all(n % a for a in range(2, n)) and quality == "pass.txt" and "20260401" <= date <= "20260407":
                readings[n].append((date, int(v)))
        return sum(sum(v for _, v in group) if old else max(group)[1] for group in readings.values())
    if i == 17:
        counts = defaultdict(list)
        for p, v in f.items():
            counts[p.split("/")[1]].append(len(re.findall(r"\bRATTLE\b", v)))
        return {"noisy.txt": lines(f"{k} {sum(v)}" for k, v in sorted(counts.items())
                                   if sum(v) >= 4 and (old or min(v) > 0))}
    if i == 18:
        scores = {l.split(",")[0]: [] for l in f["entries.csv"].splitlines()[1:] if l.endswith(",active")}
        for row in f["judging.csv"].splitlines()[1:]:
            pid, _, value = row.split(",")
            if pid in scores:
                scores[pid].append(int(value))
        means = [sum(v)/len(v) for v in scores.values()]
        return int(sum(means)) if old else sum(map(int, means))
    if i == 19:
        latest = {}
        for p, text in f.items():
            table = {}
            for line in text.splitlines()[1:]:
                key, rev, *row = line.split("\t")
                if key not in table or int(rev) > table[key][0]:
                    table[key] = (int(rev), *row)
            latest[p] = table
        operators = []
        for _, task, state, session in latest["exports/jobs.tsv"].values():
            _, operator, status = latest["exports/sessions.tsv"][session]
            if task == "encode" and state == "running" and (old or status == "open"):
                operators.append(operator)
        return f"jobs={len(operators)} operators={len(set(operators))}"
    if i == 20:
        for folder in f["search.txt"].splitlines():
            p = folder + "/reed.stamp"
            content = f.get(p, "").splitlines()
            if content and (old or content[0] == "STAMP 2" and content[-1] == "END"):
                return p
    if i == 21:
        flags = defaultdict(set)
        for p in [*f, *(dirs if old else [])]:
            if p.count("/") >= 2:
                flags[p.split("/")[1]].add(p.split("/")[-1])
        return {"release.txt": lines(k for k, names in sorted(flags.items())
                                     if "approved.txt" in names and "hold.txt" not in names)}
    if i == 22:
        options = []
        for d in dirs:
            if d.count("/") != 1:
                continue
            paths = [p for p in [*dirs, *f] if p.startswith(d + "/") and p.count("/") == 2]
            usable = sum(p.endswith(".sheet") and f.get(p, "").startswith("READY\n") for p in paths)
            if paths and (old or usable >= 2):
                options.append((len(paths), d.split("/")[-1]))
        return min(options)[1]
    if i == 23:
        counts = {p.split("/")[1]: 0 for p in dirs if p.count("/") == 1}
        for p in f:
            if p.endswith(".obs") and (old or not any(str(d / "HOLD") in f for d in PurePosixPath(p).parents)):
                counts[p.split("/")[1]] += 1
        return {"parcel_counts.csv": "parcel,count\n" + lines(f"{k},{v}" for k, v in sorted(counts.items()))}
    if i == 24:
        words = [len(l.split()) for p, v in f.items() if re.fullmatch(r"captions/[^/]+\.txt", p)
                 for l in v.splitlines()]
        total = len(words) * 2 + (sum(words) + 2) // 3
        return f"{total + (0 if old else 2 * sum(n > 6 for n in words))} seconds"
    if i == 25:
        ids = []
        for row in f["exports/render.csv"].splitlines()[1:]:
            _, uid, job, status = row.split(",")
            if uid == "1042" and status not in {"DONE", "FAILED"}:
                ids.append(re.sub(r"-r[0-9]+$", "", job))
        selected = sorted(ids if old else set(ids))
        return f"{len(selected)} " + ",".join(selected)
    if i == 26:
        counts = {p: sum(1 for l in v.splitlines() if old or l and not l.startswith("#"))
                  for p, v in f.items() if p.endswith(".txt")}
        result = []
        for p in sorted(counts):
            if p.startswith("en/") and "es/" + p[3:] in counts:
                x, y = counts[p], counts["es/" + p[3:]]
                if x != y:
                    result.append(f"{p[3:]} {x} {y}")
        return {"review.txt": lines(result)}
    if i == 27:
        limits = dict(l.split(",") for l in f["export/pools.csv"].splitlines()[1:])
        room = {}
        for l in f["export/queues.csv"].splitlines()[1:]:
            name, pool, workers, cap, running, reserved, status = l.split(",")
            if status == "open":
                maximum = int(cap) if old else min(int(cap), int(workers) * int(limits[pool]))
                room[name] = maximum - int(running) - int(reserved)
        k = max(sorted(room), key=room.get)
        return f"{k} {room[k]}"
    if i == 28:
        sizes = Counter()
        for p, v in f.items():
            if p.endswith(".txt") and (not old or p.count("/") == 2):
                sizes[p.split("/")[1]] += len(v)
        order = sorted(sizes, key=lambda k: (-sizes[k], k))
        return {"shipping.tsv": lines(f"{k}\t{sizes[k]}" for k in order if sizes[k] > 60)}
    if i == 29:
        ledger = dict(l.split("\t") for l in f["sizes.tsv"].splitlines()[1:])
        bundles = Counter()
        for p, text in f.items():
            if p.startswith("notes/") and p.endswith(".txt"):
                bundles[text.splitlines()[0]] += int(ledger[p])
        return sum(bundles.values()) // 1024 if old else sum(x // 1024 for x in bundles.values())
    if i == 30:
        submissions = defaultdict(list)
        for p, text in f.items():
            depot, rev = p[:-4].split("-")
            qty = sum(int(l) for l in text.splitlines() if re.fullmatch(r"[+-]?[0-9]+", l))
            submissions[depot].append((int(rev), qty))
        return sum(sum(n for _, n in group) if old else max(group)[1] for group in submissions.values())
    if i == 31:
        n = sum(1 for d in dirs if old or "previews" not in d.split("/"))
        m = sum(1 for p in f if old or "previews" not in p.split("/") and not p.endswith(".bak"))
        return f"{n * 2 + m} minutes"
    if i == 32:
        seen = Counter()
        result = []
        for row in sorted(l for text in f.values() for l in text.splitlines()):
            _, train, code, _ = row.split(" ", 3)
            if code == "DEL":
                seen[train] += 1
                if seen[train] == (1 if old else 2):
                    result.append(train)
        return {"repeat.txt": lines(result)}
    if i == 33:
        entries = []
        for p, v in f.items():
            if not p.endswith(".py") or {"test", "tests"}.intersection(p.split("/")):
                continue
            n = len(v.splitlines())
            if n > (3 if not old and p.split("/")[-1].startswith("route_") else 5):
                entries.append((-n, p))
        return {"oversized.txt": lines(f"{-n} {p}" for n, p in sorted(entries))}
    if i == 34:
        scores = {}
        for p, v in f.items():
            n = len(v.splitlines())
            if 5 <= n <= 7:
                count = len(re.findall(r"(?<![a-zA-Z])ferry(?![a-zA-Z])", v))
                scores[p[6:]] = 20 - n - (0 if old else 3 * max(0, count - 1))
        w = max(sorted(scores), key=scores.get)
        return f"{w} {scores[w]}"
    if i == 35:
        nums = [int(l) for l in f["checkin/bibs.txt"].splitlines()
                if re.fullmatch(r"\+?[0-9]+", l) and 10 <= int(l) <= 99]
        selected = nums if old else set(nums)
        return f"{len(selected)} {sum(selected)}"
    if i == 36:
        log = f["dispatch/east.log"] + f["dispatch/west.log"]
        sent = [int(l.split()[2]) for l in log.splitlines() if l.split()[1] == "SENT"]
        blocks = (sum(sent) + 9) // 10 if old else sum((n + 9) // 10 for n in sent)
        return (f"lines={len(log.splitlines())} words={len(log.split())} chars={len(log)} "
                f"sent={len(sent)} cents={7 * blocks}")
    if i == 37:
        latest = {}
        for row in f["records/modes.tsv"].splitlines()[1:]:
            name, rev, status, mode = row.split("\t")
            if name.startswith("pier-") and name.endswith(".csv") and (not old or status == "approved"):
                latest[name] = max(latest.get(name, (0, "", "")), (int(rev), status, mode))
        counts = Counter(mode for _, status, mode in latest.values() if status == "approved")
        total = sum(int(k, 8) * n for k, n in counts.items())
        return " ".join(f"{k}={counts[k]}" for k in sorted(counts)) + f" sum={total}"
    if i == 38:
        families = defaultdict(set)
        for folder in f["fontpaths.txt"].splitlines():
            current = defaultdict(set)
            for p, text in f.items():
                if p.startswith(folder + "/") and p.endswith(".font") and p.count("/") == 1:
                    family, styles = text.splitlines()
                    current[family].update(styles.split("=")[1].split(","))
            for family, styles in current.items():
                if old or family not in families:
                    families[family].update(styles)
        return sum("Bold" in v for v in families.values())
    if i == 39:
        paths = [p for p in [*f, *dirs] if p.startswith("exhibit/")]
        n = sum(1 for p in paths if old or "draft" not in p.split("/") and not p.endswith(".wip"))
        return {"inventory.txt": f"{n}\n"}
    if i == 40:
        active = sum(1 for l in f["shift/jobs.txt"].splitlines() if l.split()[1:] in [["render", "R"], ["render", "D"]])
        online = sum(1 for l in f["shift/cpus.txt"].splitlines()
                     if l.split()[1] == "online" and (old or l.split()[2] == "render"))
        return max(0, active - online)
    if i == 41:
        bundles = Counter()
        for l in f["archive/sizes.csv"].splitlines()[1:]:
            pier, name, status, size = l.split(",")
            if name.endswith(".log") and status == "closed":
                bundles["all" if old else pier] += int(size)
        size = sum((n + 1023) // 1024 for n in bundles.values())
        return f"{size} KiB {'FIT' if size <= 6 else 'OVER'}"
    if i == 42:
        report = []
        for d in sorted(dirs):
            if d.count("/") == 1 and "/." not in d:
                files, folders = [sum(p.startswith(d + "/") and "/." not in p
                                      and (not old or p.count("/") == 2) for p in paths)
                                  for paths in (f, dirs)]
                report.append(f"{d.split('/')[1]} {files} {folders} {'REVIEW' if folders > files else 'READY'}")
        return {"handoff.txt": lines(report)}
    if i == 43:
        rows = [r.split("\t") for r in f["planning/schedule.tsv"].splitlines()[1:]]
        latest = {r[0]: r for r in sorted(rows, key=lambda r: int(r[1]))}
        return sorted(f"workshop/{day}/{room}/{sid}" for sid, _, day, room, status
                      in (rows if old else latest.values()) if status == "confirmed")
    if i == 44:
        courses = defaultdict(list)
        for p, text in f.items():
            if p.endswith(".txt") and (old or "archive" not in p.split("/")):
                courses[p.split("/")[1]].extend(text.splitlines())
        report = []
        for name, group in sorted(courses.items()):
            n = sum(1 for l in group if re.search(r"\bhazard\b", l))
            report.append(f"{name} {n} {len(group)} {'REVIEW' if 3 * n >= len(group) else 'CLEAR'}")
        return {"checklist.txt": lines(report)}
    if i == 45:
        returned = {l.split(",")[0] for l in f["desk/returns.csv"].splitlines()[1:]}
        codes = {code for ticket, clerk, code in (r.split(",") for r in f["desk/checkouts.csv"].splitlines()[1:])
                 if clerk == "Mira" and (old or ticket not in returned)}
        return f"{len(codes)} " + " ".join(sorted(codes))
    if i == 46:
        packages = {}
        for l in f["inventory/packages.txt"].splitlines()[1:]:
            name, ver, status = l.split()
            if status == "installed":
                packages[name] = tuple(map(int, ver.split(".")))
        tide, chart = packages["tideframe"], packages["chartkit"]
        plugins = []
        for l in f["catalog/plugins.txt"].splitlines()[1:]:
            name, *versions = l.split()
            lower, upper, req = [tuple(map(int, v.split("."))) for v in versions]
            if lower <= tide < upper and (old or req[0] == chart[0] and chart >= req):
                plugins.append(name)
        return ",".join(sorted(plugins))
    if i == 47:
        eligible = []
        for row in f["roster.txt"].splitlines()[1:]:
            name, status, carriage, cpus = row.split()
            a, b, c = f["nodes/" + name].splitlines()
            usage = 1 - int(b.split()[1]) / int(a.split()[1])
            load = float(c.split()[2])
            per_core = load / int(cpus)
            if status == "ready" and carriage == "wide" and usage <= .75 and per_core <= .60:
                eligible.append((load if old else per_core, usage, name))
        return min(eligible)[2]
    if i == 48:
        visits = Counter()
        refunds = set()
        for l in f["exports/bookings.csv"].splitlines()[1:]:
            member, group, item, status = l.split(",")
            if member == "M17":
                if status == "attended":
                    visits[group, item] += 1
                elif status == "refunded":
                    refunds.add((group, item))
        count = Counter()
        for key in visits:
            if old or key not in refunds:
                count[key[0]] += visits[key] if old else 1
        return {"mia.txt": lines(f"{k} {count[k]}" for k in sorted(count)) + f"groups {len(count)}\n"}
    if i == 49:
        selected = {}
        valid = {}
        for l in f["intake.txt"].splitlines():
            shoot, p = l.split()
            if p in dirs:
                valid[p] = None
                selected.setdefault(shoot, p)
        paths = valid if old else dict.fromkeys(selected.values())
        return f"{len(paths)} " + " ".join(paths)
    if i == 50:
        stock = Counter()
        for p, v in f.items():
            if p.endswith(".txt") and (old or not p.endswith("_test.txt")):
                stock[p.split("/")[1]] += sum(map(int, v.splitlines()))
        return {"net_stock.txt": lines(f"{k} {stock[k]}" for k in sorted(stock))}
    if i == 51:
        latest = {}
        for l in f["shipping/bookings.csv"].splitlines()[1:]:
            ident, rev, dock, status, date = l.split(",")
            keep = dock == "East" and status == "READY"
            if keep or not old:
                latest[ident] = max(latest.get(ident, (0,)), (int(rev), keep, date))
        records = [datetime.strptime(date, "%d/%m/%Y").date().isoformat() + "," + k
                   for k, (_, keep, date) in latest.items() if keep]
        return {"shipping/calendar.csv": "date,shipment\n" + lines(sorted(records))}
    if i == 52:
        pattern = "rain" if old else r"\brain\b"
        return sum(1 for p, v in f.items() if re.fullmatch(r"weather/shift/[^/]+\.txt", p)
                   for l in v.splitlines() if re.search(pattern, l, re.I))
    if i == 53:
        daily = Counter()
        for l in f["market/orders.csv"].splitlines()[1:]:
            date, _, _, seller, status = l.split(",")
            if seller == "Mara Cole" and status == "paid":
                daily[date] += 1
        dates = sorted(k for k, n in daily.items() if old or n >= 3)
        return str(sum(daily[k] for k in dates)) + " " + " ".join(dates)
    if i == 54:
        contents = [v for p, v in f.items() if p.startswith("readings/")]
        return sum(16 * ((len(v) + 15) // 16) for v in (contents if old else set(contents)))
    if i == 55:
        seats = {}
        for l in f["boxoffice/seats.txt"].splitlines():
            seat, show, status = l.split()
            if show == "evening" and (not old or status == "reserved"):
                seats[seat] = status
        return {f"tickets/seat-{int(k):02}.txt": "" for k, v in seats.items() if v == "reserved"}
    if i == 56:
        total = 0
        for row in f["sizes.tsv"].splitlines():
            p, size = row.split("\t")
            if re.fullmatch(r"readings/station-[0-9]{2}\.csv", p) and (old or p in f):
                total += int(size)
        return f"{(total+1023)//1024} KiB"
    if i == 57:
        scores = {}
        for key in ["cedar", "flint"]:
            root = "maps/" + key
            files = [p for p in f if p.startswith(root + "/")]
            populated = {str(PurePosixPath(p).parent) for p in files}
            folders = sum(d.startswith(root + "/") and (old or d in populated) for d in dirs)
            scores[key] = len(files) + 3 * folders
        w = max(sorted(scores), key=scores.get)
        return f"{w} {scores[w]}"
    if i == 58:
        returns = Counter()
        for l in f["stock/returns.csv"].splitlines()[1:]:
            receipt, amount, status = l.split(",")
            if not old and status == "approved":
                returns[receipt] += int(amount)
        total = Counter()
        for l in f["stock/ledger.csv"].splitlines()[1:]:
            receipt, cafe, kind, qty = l.split(",")
            if cafe == "Harbor":
                total[kind] += int(qty) - returns[receipt]
        return {"stock/restock.txt": lines(f"{k} {total[k]}" for k in sorted(total))}
    if i == 59:
        formats = {PurePosixPath(p).suffix[1:].lower() for p in f if PurePosixPath(p).suffix
                   and not p.endswith(".meta") and (old or f.get(p + ".meta", "").startswith("approved\n"))}
        return f"{len(formats)} " + " ".join(sorted(formats))
    if i == 60:
        profile = f["config/profile"].strip()
        installed = dict(l.split() for l in f["records/installed"].splitlines())
        rules = defaultdict(dict)
        for l in f["policy/versions"].splitlines():
            key, package, ver = l.split()
            if key in {"common", profile}:
                rules[package][key] = tuple(map(int, ver.split(".")))
        upgrades = []
        for name, policy in sorted(rules.items()):
            minimum = max(policy.values()) if old else policy.get(profile, policy.get("common"))
            if name in installed and tuple(map(int, installed[name].split("."))) < minimum:
                upgrades.append(name + " " + ".".join(map(str, minimum)))
        return {"upgrades.txt": lines(upgrades)}
    if i == 61:
        report = []
        for key in f["galleries.txt"].splitlines():
            n = sum(1 for p, v in f.items() if p.startswith("labels/" + key + "/")
                    and p.count("/") == 2 and "/." not in p and p.endswith(".txt") and (old or v))
            report.append(f"{key}={3*n+2 if n else 0}")
        return " ".join(report)
    if i == 62:
        paths = dict.fromkeys(f["queue.txt"].splitlines())
        return {"search.txt": lines(p for p in paths if p in dirs and
                                    (old or f.get(p + "/status.txt", "").startswith("READY\n")))}
    if i == 63:
        by_suffix = Counter()
        for p, text in f.items():
            if "archive" not in p.split("/"):
                records = text.splitlines()
                by_suffix[PurePosixPath(p).suffix] += (len(records[1:]) if old else
                                                       sum(not l.startswith("HEADER|") for l in records))
        return " ".join(str(by_suffix[k]) for k in [".walk", ".bike", ".car"])
    raise ValueError(i)

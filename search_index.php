<?php
/* ============================================================================
   NUBILIOUS SEARCH INDEX (search_index.php): LEPSA's own search, no outside search engine.
   Reads nubilious_index.db (made by NubiliousBot, kept in a PRIVATE Hugging Face dataset), keeps a copy in /tmp and refreshes it
   at most every 15 minutes (a cheap "not changed" check first, so nothing is downloaded when the index is the same).

   Env (Render):  HF_SEARCH_REPO   e.g. Saura123/nubilious-search-index
                  HF_TOKEN         read access is enough here
   Without HF_SEARCH_REPO every function returns null / [] and LEPSA behaves exactly as before.

   Use:  require_once "search_index.php";  $r = nbiSearch("chandrayaan 4 launch", 8);
         $r = ["context" => text for the model, "sources" => [["title","url"]...], "images" => [["image_url","alt","source_url","domain"]...]] or null
   Test: /search_index.php?key=LEPSA_CRON_KEY&q=your+words
   ============================================================================ */

function nbiRepo() { return trim((string)getenv("HF_SEARCH_REPO")); }
function nbiOn() { return nbiRepo() !== "" && class_exists("SQLite3"); }
function nbiPath() { return rtrim(sys_get_temp_dir(), "/") . "/nubilious_index.db"; }
function nbiBase() { return rtrim(trim((string)getenv("HF_ENDPOINT")) ?: "https://huggingface.co", "/"); }

/* make sure a recent copy of the index is on disk; returns the path or "" */
function nbiEnsure() {
    if (!nbiOn()) return "";
    $p = nbiPath(); $etagF = $p . ".etag"; $failF = $p . ".fail"; $chkF = $p . ".chk";
    $have = is_file($p) && filesize($p) > 4096;
    if ($have && @filemtime($chkF) && time() - filemtime($chkF) < 900) return $p;            // checked in the last 15 minutes
    if (is_file($failF) && time() - filemtime($failF) < 300) return $have ? $p : "";          // a recent failure: do not retry on every request
    $tok = trim((string)getenv("HF_TOKEN"));
    $url = nbiBase() . "/datasets/" . nbiRepo() . "/resolve/main/nubilious_index.db";
    $hdr = ["User-Agent: LEPSA-NubiliousIndex/1.0"];
    if ($tok !== "") $hdr[] = "Authorization: Bearer " . $tok;
    if ($have && is_file($etagF)) $hdr[] = "If-None-Match: " . trim((string)@file_get_contents($etagF));
    $tmp = $p . ".dl" . getmypid(); $fh = @fopen($tmp, "wb"); if (!$fh) return $have ? $p : "";
    $etag = "";
    $ch = curl_init($url);
    curl_setopt_array($ch, [CURLOPT_HTTPHEADER => $hdr, CURLOPT_FILE => $fh, CURLOPT_FOLLOWLOCATION => true, CURLOPT_MAXREDIRS => 4, CURLOPT_CONNECTTIMEOUT => 6, CURLOPT_TIMEOUT => 40,
        CURLOPT_HEADERFUNCTION => function ($c, $line) use (&$etag) { if (stripos($line, "etag:") === 0) $etag = trim(substr($line, 5)); return strlen($line); }]);
    if (function_exists("lepsaSslApply")) lepsaSslApply($ch);
    curl_exec($ch); $code = (int)curl_getinfo($ch, CURLINFO_HTTP_CODE); curl_close($ch); fclose($fh);
    if ($code === 304 && $have) { @unlink($tmp); @touch($chkF); return $p; }
    if ($code === 200 && filesize($tmp) > 4096) {
        $head = (string)@file_get_contents($tmp, false, null, 0, 16);
        if (strpos($head, "SQLite format 3") === 0) {
            @rename($tmp, $p); if ($etag !== "") @file_put_contents($etagF, $etag); @touch($chkF); @unlink($failF);
            foreach (["-wal", "-shm"] as $e) @unlink($p . $e);
            return $p;
        }
    }
    @unlink($tmp); @touch($failF);
    return $have ? $p : "";
}

function nbiStop() { static $s = null; if ($s === null) $s = array_flip(["the","a","an","is","are","was","were","of","to","in","on","for","and","or","what","who","how","why","when","where","which","with","about","kya","hai","ka","ki","ke","me","mein","se","ko","aur","tell","me","please","latest","news","today"]); return $s; }

function nbiTokens($q) {
    preg_match_all('/[\p{L}\p{N}]{2,}/u', mb_strtolower((string)$q, "UTF-8"), $m);
    $out = [];
    foreach ($m[0] as $w) { if (!isset(nbiStop()[$w]) && !in_array($w, $out, true)) $out[] = $w; }
    if (!$out) { foreach ($m[0] as $w) if (!in_array($w, $out, true)) $out[] = $w; }   // a question of only small words: use them anyway
    return array_slice($out, 0, 8);
}

/* a picture is used only when its title/caption holds at least half of the question's words */
function nbiPicMatches($toks, $text) {
    if (!$toks) return false; $t = mb_strtolower((string)$text, "UTF-8"); $hit = 0;
    foreach ($toks as $w) if (mb_strpos($t, $w) !== false) $hit++;
    return $hit >= max(1, (int)ceil(count($toks) / 2));
}
function nbiRows($db, $match, $limit) {
    $sql = "SELECT url, domain, published_at, image_url, title, image_alt, snippet(web_index, 6, '', '', '...', 32) AS snippet, bm25(web_index, 0, 0, 0, 0, 5.0, 3.0, 1.0) AS rank
            FROM web_index WHERE web_index MATCH :m ORDER BY rank LIMIT " . (int)$limit;
    $st = @$db->prepare($sql); if (!$st) return [];
    $st->bindValue(":m", $match, SQLITE3_TEXT);
    $r = @$st->execute(); if (!$r) return [];
    $rows = []; while ($x = $r->fetchArray(SQLITE3_ASSOC)) $rows[] = $x;
    return $rows;
}

function nbiSearch($query, $limit = 8) {
    $p = nbiEnsure(); if ($p === "") return null;
    $toks = nbiTokens($query); if (!$toks) return null;
    try { $db = new SQLite3($p, SQLITE3_OPEN_READONLY); $db->busyTimeout(2000); } catch (Throwable $e) { return null; }
    $rows = [];
    try {
        $q = array_map(function ($t) { return '"' . str_replace('"', '', $t) . '"'; }, $toks);
        $rows = nbiRows($db, implode(" AND ", $q), $limit);
        if (count($rows) < 3 && count($toks) > 1) {                       // too strict: allow any word, then keep only rows that hold at least half of the words
            $more = nbiRows($db, implode(" OR ", $q), $limit * 3);
            $need = max(2, (int)ceil(count($toks) / 2));
            foreach ($more as $r) {
                $hay = mb_strtolower($r["title"] . " " . $r["snippet"] . " " . $r["image_alt"], "UTF-8"); $hit = 0;
                foreach ($toks as $t) if (mb_strpos($hay, $t) !== false) $hit++;
                if ($hit >= $need) $rows[] = $r;
            }
        }
    } catch (Throwable $e) { $rows = []; }
    $db->close();
    $seen = []; $uniq = [];
    foreach ($rows as $r) { if (isset($seen[$r["url"]])) continue; $seen[$r["url"]] = 1; $uniq[] = $r; }
    $uniq = array_slice($uniq, 0, $limit);
    if (count($uniq) < 1) return null;                                    // nothing relevant: the caller uses its other search sources
    $ctx = ""; $src = []; $imgs = []; $seenImg = [];
    foreach (array_slice($uniq, 0, 6) as $r) {
        $when = trim((string)$r["published_at"]);
        $ctx .= "- " . $r["title"] . ($when !== "" ? " [" . mb_substr($when, 0, 25, "UTF-8") . "]" : "") . ": " . mb_substr(trim((string)$r["snippet"]), 0, 320, "UTF-8") . " (" . $r["url"] . ")\n";
        $src[] = ["title" => mb_substr((string)$r["title"], 0, 60, "UTF-8"), "url" => $r["url"]];
    }
    foreach ($uniq as $r) {
        $iu = (string)$r["image_url"];
        if ($iu === "" || strpos($iu, "https://") !== 0 || isset($seenImg[$iu])) continue;
        if (!nbiPicMatches($toks, $r["title"] . " " . $r["image_alt"])) continue;      // the picture's own caption must be about the question
        $seenImg[$iu] = 1;
        $imgs[] = ["image_url" => $iu, "alt" => mb_substr((string)($r["image_alt"] ?: $r["title"]), 0, 140, "UTF-8"), "source_url" => $r["url"], "domain" => $r["domain"]];
        if (count($imgs) >= 4) break;
    }
    return ["context" => trim($ctx), "sources" => $src, "images" => $imgs];
}


/* Pictures for a topic from the index only: [["image_url","alt","source_url","domain"], ...] (up to $n); [] when it has none. */
function nbiImages($query, $n = 4) {
    $p = nbiEnsure(); if ($p === "") return [];
    $toks = nbiTokens($query); if (!$toks) return [];
    try { $db = new SQLite3($p, SQLITE3_OPEN_READONLY); $db->busyTimeout(2000); } catch (Throwable $e) { return []; }
    $out = [];
    try {
        $q = array_map(function ($t) { return '"' . str_replace('"', '', $t) . '"'; }, $toks);
        $st = @$db->prepare("SELECT url, domain, image_url, title, image_alt FROM web_index WHERE web_index MATCH :m AND image_url != '' ORDER BY bm25(web_index, 0, 0, 0, 0, 5.0, 3.0, 1.0) LIMIT 12");
        if ($st) {
            $st->bindValue(":m", implode(" AND ", $q), SQLITE3_TEXT); $r = @$st->execute(); $seen = [];
            while ($r && ($x = $r->fetchArray(SQLITE3_ASSOC))) {
                $iu = (string)$x["image_url"]; if (strpos($iu, "https://") !== 0 || isset($seen[$iu])) continue;
                if (!nbiPicMatches($toks, $x["title"] . " " . $x["image_alt"])) continue; $seen[$iu] = 1;
                $out[] = ["image_url" => $iu, "alt" => mb_substr((string)($x["image_alt"] ?: $x["title"]), 0, 140, "UTF-8"), "source_url" => $x["url"], "domain" => $x["domain"]];
                if (count($out) >= $n) break;
            }
        }
    } catch (Throwable $e) {}
    $db->close();
    return $out;
}

/* test endpoint (needs the cron key) */
if (PHP_SAPI !== "cli" && basename((string)($_SERVER["SCRIPT_FILENAME"] ?? "")) === "search_index.php") {
    header("Content-Type: application/json; charset=utf-8"); header("Cache-Control: no-store");
    $k = (string)getenv("LEPSA_CRON_KEY");
    if ($k === "" || !hash_equals($k, (string)($_GET["key"] ?? ""))) { http_response_code(403); echo json_encode(["ok" => false]); exit; }
    $t = microtime(true); $r = nbiSearch((string)($_GET["q"] ?? ""), 8);
    echo json_encode(["ok" => true, "on" => nbiOn(), "ms" => round((microtime(true) - $t) * 1000), "result" => $r], JSON_UNESCAPED_UNICODE); exit;
}

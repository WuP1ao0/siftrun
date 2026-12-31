pub(crate) const MIN_STREAM_FLUSH_BYTES: usize = 4;

pub(crate) struct StreamCoalescer {
    pending: Vec<u8>,
    flush_bytes: usize,
    flush_interval_ms: u64,
    pending_since_ms: Option<i64>,
}

impl StreamCoalescer {
    pub(crate) fn new(flush_bytes: usize, flush_interval_ms: u64) -> Self {
        let bounded_flush_bytes = flush_bytes.max(MIN_STREAM_FLUSH_BYTES);
        Self {
            pending: Vec::with_capacity(bounded_flush_bytes.min(65_536)),
            flush_bytes: bounded_flush_bytes,
            flush_interval_ms,
            pending_since_ms: None,
        }
    }

    pub(crate) fn push(&mut self, bytes: &[u8], now_ms: i64) -> Vec<Vec<u8>> {
        if bytes.is_empty() {
            return Vec::new();
        }
        if self.pending.is_empty() {
            self.pending_since_ms = Some(now_ms);
        }
        self.pending.extend_from_slice(bytes);

        let mut frames = Vec::new();
        let mut flushed = false;

        while self.pending.len() >= self.flush_bytes {
            let window = &self.pending[..self.flush_bytes];
            let split_at = find_frame_split(window);
            if split_at == 0 {
                break;
            }
            let frame: Vec<u8> = self.pending.drain(..split_at).collect();
            frames.push(frame);
            flushed = true;
        }

        if flushed {
            self.pending_since_ms = if self.pending.is_empty() {
                None
            } else {
                Some(now_ms)
            };
            return frames;
        }

        if !self.pending.is_empty() {
            let since = self.pending_since_ms.unwrap_or(now_ms);
            if now_ms < since {
                self.pending_since_ms = Some(now_ms);
            } else {
                let elapsed_ms = u64::try_from(now_ms.saturating_sub(since)).unwrap_or(u64::MAX);
                if elapsed_ms >= self.flush_interval_ms
                    && let Some(split_at) = find_line_boundary(&self.pending)
                {
                    let frame: Vec<u8> = self.pending.drain(..split_at).collect();
                    frames.push(frame);
                    self.pending_since_ms = if self.pending.is_empty() {
                        None
                    } else {
                        Some(now_ms)
                    };
                }
            }
        }

        frames
    }

    pub(crate) fn flush_if_due(&mut self, now_ms: i64) -> Option<Vec<u8>> {
        if self.pending.is_empty() {
            return None;
        }
        let since = self.pending_since_ms.unwrap_or(now_ms);
        if now_ms < since {
            self.pending_since_ms = Some(now_ms);
            return None;
        }
        let elapsed_ms = u64::try_from(now_ms.saturating_sub(since)).unwrap_or(u64::MAX);
        if elapsed_ms < self.flush_interval_ms {
            return None;
        }
        let split_at = find_frame_split(&self.pending);
        if split_at == 0 {
            return None;
        }
        let frame: Vec<u8> = self.pending.drain(..split_at).collect();
        self.pending_since_ms = if self.pending.is_empty() {
            None
        } else {
            Some(now_ms)
        };
        Some(frame)
    }

    pub(crate) fn pending_needs_newline(&self) -> bool {
        !self.pending.is_empty() && self.pending.last() != Some(&b'\n')
    }

    pub(crate) fn finish(&mut self) -> Option<Vec<u8>> {
        self.pending_since_ms = None;
        if self.pending.is_empty() {
            None
        } else {
            Some(std::mem::take(&mut self.pending))
        }
    }
}

fn find_line_boundary(window: &[u8]) -> Option<usize> {
    window
        .iter()
        .rposition(|&b| b == b'\n')
        .or_else(|| window.iter().rposition(|&b| b == b'\r'))
        .map(|idx| idx + 1)
}

pub(crate) fn find_frame_split(window: &[u8]) -> usize {
    find_line_boundary(window).unwrap_or_else(|| utf8_safe_prefix_len(window))
}

pub(crate) fn utf8_safe_prefix_len(bytes: &[u8]) -> usize {
    let mut pos = 0;
    while pos < bytes.len() {
        match std::str::from_utf8(&bytes[pos..]) {
            Ok(_) => return bytes.len(),
            Err(err) => {
                pos += err.valid_up_to();
                match err.error_len() {
                    Some(invalid_len) => {
                        pos += invalid_len;
                    }
                    None => {
                        return pos;
                    }
                }
            }
        }
    }
    pos
}

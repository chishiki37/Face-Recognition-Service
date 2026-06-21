import React, { useCallback, useEffect, useRef, useState } from 'react'

interface Person {
  id: string
  name: string
  details: string
  created_at: string
  photo_count: number
}

interface PhotoRef {
  filename: string
  url: string
}

interface Match {
  person_id: string
  name: string
  details: string
  confidence: number
  bbox?: number[] // [x1, y1, x2, y2]
}

interface IdentifyResult {
  matches: Match[]
  no_match: boolean
  processing_ms?: number
  image_size?: number[] // [w, h]
}

interface EnrollResult {
  person: Person
  embeddings_added: number
  total_embeddings_for_person: number
}

type TestMode = 'camera' | 'photo' | 'video'
type ToastKind = 'success' | 'error' | 'warning' | 'info'
interface Toast {
  id: number
  kind: ToastKind
  message: string
}

const API_BASE = ''

// --------------------------- API helper ---------------------------
// Centralized fetch so every call gets consistent, surfaced error handling
// (the old code swallowed failures, which is partly why uploads felt broken).
async function api<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(`${API_BASE}${path}`, init)
  } catch (e: any) {
    throw new Error(`Network error reaching the service: ${e?.message || e}. Is the server running?`)
  }
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`
    try {
      const body = await res.json()
      if (body?.detail) detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch {
      /* ignore non-json bodies */
    }
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

export default function App() {
  const [people, setPeople] = useState<Person[]>([])
  const [photosByPerson, setPhotosByPerson] = useState<Record<string, PhotoRef[]>>({})
  const [health, setHealth] = useState<{ people_count: number; total_embeddings: number } | null>(null)
  const [online, setOnline] = useState<boolean | null>(null)

  // Toasts
  const [toasts, setToasts] = useState<Toast[]>([])
  const toastId = useRef(0)
  const pushToast = useCallback((kind: ToastKind, message: string) => {
    const id = ++toastId.current
    setToasts((t) => [...t, { id, kind, message }])
    const ttl = kind === 'error' || kind === 'warning' ? 7000 : 4000
    setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), ttl)
  }, [])

  // Enrollment
  const [newName, setNewName] = useState('')
  const [newDetails, setNewDetails] = useState('')
  const [newImageFiles, setNewImageFiles] = useState<File[]>([])
  const [creating, setCreating] = useState(false)
  const [dragOver, setDragOver] = useState(false)

  // Editing
  const [editingPerson, setEditingPerson] = useState<Person | null>(null)
  const [editName, setEditName] = useState('')
  const [editDetails, setEditDetails] = useState('')
  const [savingEdit, setSavingEdit] = useState(false)

  // Test section
  const [activeTestMode, setActiveTestMode] = useState<TestMode>('photo')
  const [minConfidence, setMinConfidence] = useState(0.6)

  // Live camera
  const videoRef = useRef<HTMLVideoElement>(null)
  const [isCameraActive, setIsCameraActive] = useState(false)
  const [cameraStream, setCameraStream] = useState<MediaStream | null>(null)

  // Photo / Video upload + preview
  const [uploadedImage, setUploadedImage] = useState<string | null>(null)
  const [uploadedVideo, setUploadedVideo] = useState<string | null>(null)
  const videoUploadRef = useRef<HTMLVideoElement>(null)

  // Results + tagging
  const [testResult, setTestResult] = useState<IdentifyResult | null>(null)
  const [testing, setTesting] = useState(false)
  const resultCanvasRef = useRef<HTMLCanvasElement>(null)
  const [lastBase64, setLastBase64] = useState<string | null>(null)

  // ---------------- Data loading ----------------

  const loadPeople = useCallback(async () => {
    const data = await api<Person[]>('/v1/people')
    setPeople(data)
    // Fetch thumbnails for each person (small personal gallery → fine to fan out).
    const entries = await Promise.all(
      data.map(async (p) => {
        try {
          const r = await api<{ photos: PhotoRef[] }>(`/v1/people/${p.id}/photos`)
          return [p.id, r.photos] as const
        } catch {
          return [p.id, []] as const
        }
      })
    )
    setPhotosByPerson(Object.fromEntries(entries))
  }, [])

  const loadHealth = useCallback(async () => {
    const data = await api<{ people_count: number; total_embeddings: number }>('/health')
    setHealth({ people_count: data.people_count, total_embeddings: data.total_embeddings })
    setOnline(true)
  }, [])

  const refreshAll = useCallback(async () => {
    try {
      await Promise.all([loadPeople(), loadHealth()])
    } catch (e: any) {
      setOnline(false)
      pushToast('error', e.message)
    }
  }, [loadPeople, loadHealth, pushToast])

  useEffect(() => {
    refreshAll()
  }, [refreshAll])

  // ---------------- Enrollment ----------------

  const addFiles = (files: FileList | File[]) => {
    const imgs = Array.from(files).filter((f) => f.type.startsWith('image/'))
    if (imgs.length === 0) {
      pushToast('warning', 'Those files are not images.')
      return
    }
    setNewImageFiles((prev) => [...prev, ...imgs])
  }

  const handleImageSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files?.length) {
      addFiles(e.target.files)
      e.target.value = ''
    }
  }

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault()
    setDragOver(false)
    if (e.dataTransfer.files?.length) addFiles(e.dataTransfer.files)
  }

  const reportEnroll = (result: EnrollResult, label: string) => {
    if (result.embeddings_added === 0) {
      pushToast(
        'warning',
        `${label} saved, but no face was detected. Recognition won't work until you add a clear, front-facing, well-lit photo.`
      )
    } else {
      pushToast('success', `${label}: learned ${result.embeddings_added} face${result.embeddings_added === 1 ? '' : 's'}.`)
    }
  }

  const createPerson = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!newName.trim() || newImageFiles.length === 0) {
      pushToast('warning', 'Name and at least one photo are required.')
      return
    }

    setCreating(true)
    const form = new FormData()
    form.append('name', newName.trim())
    form.append('details', newDetails.trim())
    newImageFiles.forEach((file) => form.append('images', file))

    try {
      const result = await api<EnrollResult>('/v1/people', { method: 'POST', body: form })
      reportEnroll(result, result.person.name)
      setNewName('')
      setNewDetails('')
      setNewImageFiles([])
      await refreshAll()
    } catch (err: any) {
      pushToast('error', 'Failed to enroll: ' + err.message)
    } finally {
      setCreating(false)
    }
  }

  const addPhotosToPerson = async (person: Person, files: FileList) => {
    const form = new FormData()
    Array.from(files).forEach((f) => form.append('images', f))
    try {
      const result = await api<EnrollResult>(`/v1/people/${person.id}/photos`, { method: 'POST', body: form })
      reportEnroll(result, person.name)
      await refreshAll()
    } catch (e: any) {
      pushToast('error', 'Failed to add photos: ' + e.message)
    }
  }

  const startEdit = (p: Person) => {
    setEditingPerson(p)
    setEditName(p.name)
    setEditDetails(p.details)
  }

  const saveEdit = async () => {
    if (!editingPerson) return
    setSavingEdit(true)
    try {
      await api<Person>(`/v1/people/${editingPerson.id}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: editName.trim(), details: editDetails.trim() }),
      })
      pushToast('success', 'Updated.')
      setEditingPerson(null)
      await refreshAll()
    } catch (e: any) {
      pushToast('error', 'Failed to update: ' + e.message)
    } finally {
      setSavingEdit(false)
    }
  }

  const deletePerson = async (id: string, name: string) => {
    if (!confirm(`Delete ${name}? This removes their photos and embeddings.`)) return
    try {
      await api(`/v1/people/${id}`, { method: 'DELETE' })
      pushToast('info', `Deleted ${name}.`)
      await refreshAll()
    } catch (e: any) {
      pushToast('error', 'Failed to delete: ' + e.message)
    }
  }

  // ---------------- Recognition Tester ----------------

  const clearTestState = () => {
    setTestResult(null)
    setUploadedImage(null)
    setUploadedVideo(null)
    setLastBase64(null)
    const c = resultCanvasRef.current
    if (c) c.getContext('2d')?.clearRect(0, 0, c.width, c.height)
  }

  const captureFrameFromVideo = (video: HTMLVideoElement): string => {
    const canvas = document.createElement('canvas')
    canvas.width = video.videoWidth || 640
    canvas.height = video.videoHeight || 480
    const ctx = canvas.getContext('2d')!
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
    return canvas.toDataURL('image/jpeg', 0.85).split(',')[1]
  }

  const runIdentify = async (base64: string) => {
    setTesting(true)
    setTestResult(null)
    setLastBase64(base64)
    try {
      const data = await api<IdentifyResult>('/v1/identify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: base64, min_confidence: minConfidence, top_k: 5 }),
      })
      setTestResult(data)
      drawTaggingVisualization(base64, data)
      if (data.no_match || data.matches.length === 0) {
        pushToast('info', `No confident match above ${(minConfidence * 100).toFixed(0)}%.`)
      }
    } catch (e: any) {
      pushToast('error', 'Identify failed: ' + e.message)
    } finally {
      setTesting(false)
    }
  }

  const drawTaggingVisualization = (base64: string, result: IdentifyResult) => {
    const canvas = resultCanvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d', { willReadFrequently: true })!
    const img = new Image()

    img.onload = () => {
      const maxW = 720
      const scale = img.width > maxW ? maxW / img.width : 1
      canvas.width = Math.floor(img.width * scale)
      canvas.height = Math.floor(img.height * scale)
      ctx.clearRect(0, 0, canvas.width, canvas.height)
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height)

      if (!result.matches || result.matches.length === 0) {
        ctx.fillStyle = 'rgba(245, 158, 11, 0.9)'
        ctx.fillRect(0, 0, canvas.width, 30)
        ctx.fillStyle = '#fff'
        ctx.font = 'bold 15px system-ui'
        ctx.fillText('No confident match', 12, 20)
        return
      }

      const [origW, origH] = result.image_size || [img.width, img.height]
      const sx = canvas.width / origW
      const sy = canvas.height / origH

      result.matches.forEach((match, idx) => {
        if (!match.bbox) return
        const [x1, y1, x2, y2] = match.bbox
        const dx1 = x1 * sx
        const dy1 = y1 * sy
        const dx2 = x2 * sx
        const dy2 = y2 * sy
        const color = idx === 0 ? '#10b981' : '#3b82f6'

        ctx.strokeStyle = color
        ctx.lineWidth = 3
        ctx.strokeRect(dx1, dy1, dx2 - dx1, dy2 - dy1)

        const label = `${match.name} ${(match.confidence * 100).toFixed(0)}%`
        ctx.font = 'bold 15px system-ui'
        const textWidth = ctx.measureText(label).width + 12
        ctx.fillStyle = color
        ctx.fillRect(dx1, Math.max(0, dy1 - 24), textWidth, 22)
        ctx.fillStyle = '#ffffff'
        ctx.fillText(label, dx1 + 6, Math.max(18, dy1 - 7))
      })
    }
    img.src = `data:image/jpeg;base64,${base64}`
  }

  // === CAMERA MODE ===
  const startCamera = async () => {
    if (!navigator.mediaDevices?.getUserMedia) {
      pushToast(
        'warning',
        'Camera is blocked: browsers only allow it on https or localhost. From your MacBook run `ssh -L 8765:localhost:8765 <host>` then open http://localhost:8765. Upload Photo/Video work without that.'
      )
      return
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } },
      })
      if (videoRef.current) videoRef.current.srcObject = stream
      setCameraStream(stream)
      setIsCameraActive(true)
      clearTestState()
    } catch (err) {
      pushToast('error', 'Could not access camera: ' + err)
    }
  }

  const stopCamera = () => {
    cameraStream?.getTracks().forEach((t) => t.stop())
    if (videoRef.current) videoRef.current.srcObject = null
    setCameraStream(null)
    setIsCameraActive(false)
  }

  const captureAndIdentifyFromCamera = async () => {
    const video = videoRef.current
    if (!video) return
    await runIdentify(captureFrameFromVideo(video))
  }

  // === PHOTO MODE ===
  const handlePhotoUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    clearTestState()
    const reader = new FileReader()
    reader.onload = (ev) => setUploadedImage(ev.target?.result as string)
    reader.readAsDataURL(file)
  }

  const identifyUploadedPhoto = async () => {
    if (!uploadedImage) return
    await runIdentify(uploadedImage.split(',')[1])
  }

  // === VIDEO MODE ===
  const handleVideoUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    clearTestState()
    setUploadedVideo(URL.createObjectURL(file))
  }

  const identifyCurrentVideoFrame = async () => {
    const video = videoUploadRef.current
    if (!video) return
    await runIdentify(captureFrameFromVideo(video))
  }

  useEffect(() => () => cameraStream?.getTracks().forEach((t) => t.stop()), [cameraStream])

  const reRunWithThreshold = async () => {
    if (lastBase64) await runIdentify(lastBase64)
  }

  // ---------------- Render ----------------

  const toastStyle: Record<ToastKind, string> = {
    success: 'bg-emerald-600',
    error: 'bg-red-600',
    warning: 'bg-amber-500',
    info: 'bg-zinc-800',
  }

  return (
    <div className="min-h-screen bg-zinc-50 text-zinc-900">
      {/* Toasts */}
      <div className="fixed top-4 right-4 z-[100] flex flex-col gap-2 w-[min(92vw,380px)]">
        {toasts.map((t) => (
          <div
            key={t.id}
            className={`${toastStyle[t.kind]} text-white text-sm px-4 py-3 rounded-xl shadow-lg`}
          >
            {t.message}
          </div>
        ))}
      </div>

      <header className="border-b bg-white/80 backdrop-blur sticky top-0 z-20">
        <div className="max-w-6xl mx-auto px-6 py-3.5 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-2xl bg-zinc-900 text-white flex items-center justify-center font-mono text-sm tracking-[3px]">
              VC
            </div>
            <div>
              <div className="font-semibold text-xl tracking-tight leading-tight">VisionClaw People</div>
              <div className="text-[11px] text-zinc-500">Private face memory · local & local network only</div>
            </div>
          </div>
          <div className="flex items-center gap-4 text-sm">
            {health && (
              <span className="text-zinc-600 hidden sm:inline tabular-nums">
                {health.people_count} people · {health.total_embeddings} faces
              </span>
            )}
            <span
              className={`inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-1 rounded-full ${
                online === false ? 'bg-red-50 text-red-600' : 'bg-emerald-50 text-emerald-700'
              }`}
            >
              <span className={`w-1.5 h-1.5 rounded-full ${online === false ? 'bg-red-500' : 'bg-emerald-500'}`} />
              {online === false ? 'OFFLINE' : 'LOCAL'}
            </span>
          </div>
        </div>
      </header>

      <div className="max-w-6xl mx-auto px-6 py-8 space-y-12">
        {/* ==================== ENROLL & MANAGE ==================== */}
        <section>
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-xl font-semibold tracking-tight">Enroll &amp; manage people</h2>
              <p className="text-sm text-zinc-500">Add one or more clear, front-facing photos. More angles = better recognition.</p>
            </div>
            <button onClick={refreshAll} className="text-sm px-3 py-1.5 rounded-xl border bg-white hover:bg-zinc-50 transition">
              Refresh
            </button>
          </div>

          <div className="bg-white rounded-3xl border p-6 mb-6 shadow-sm">
            <form onSubmit={createPerson} className="space-y-5">
              <div className="grid grid-cols-1 md:grid-cols-5 gap-5">
                <div className="md:col-span-2 space-y-4">
                  <div>
                    <label className="text-xs uppercase tracking-widest text-zinc-500 block mb-1.5">Full name</label>
                    <input
                      value={newName}
                      onChange={(e) => setNewName(e.target.value)}
                      className="w-full border rounded-2xl px-4 py-2.5 text-lg focus:outline-none focus:ring-2 focus:ring-zinc-900"
                      placeholder="Jordan Lee"
                    />
                  </div>
                  <div>
                    <label className="text-xs uppercase tracking-widest text-zinc-500 block mb-1.5">Details (spoken back by the glasses)</label>
                    <textarea
                      value={newDetails}
                      onChange={(e) => setNewDetails(e.target.value)}
                      className="w-full border rounded-2xl px-4 py-2.5 min-h-[92px] focus:outline-none focus:ring-2 focus:ring-zinc-900"
                      placeholder="Coworker on the platform team. Loves spicy food and trail running."
                    />
                  </div>
                </div>

                <div className="md:col-span-3">
                  <label className="text-xs uppercase tracking-widest text-zinc-500 block mb-1.5">Photos</label>
                  <label
                    onDragOver={(e) => {
                      e.preventDefault()
                      setDragOver(true)
                    }}
                    onDragLeave={() => setDragOver(false)}
                    onDrop={onDrop}
                    className={`flex flex-col items-center justify-center text-center border-2 border-dashed rounded-2xl px-6 py-8 cursor-pointer transition ${
                      dragOver ? 'border-zinc-900 bg-zinc-50' : 'border-zinc-300 hover:border-zinc-400 hover:bg-zinc-50'
                    }`}
                  >
                    <input type="file" multiple accept="image/*" onChange={handleImageSelect} className="hidden" />
                    <div className="text-3xl mb-1">📸</div>
                    <div className="text-sm font-medium">Click to choose, or drag &amp; drop</div>
                    <div className="text-xs text-zinc-500 mt-0.5">Multiple supported · JPEG / PNG</div>
                  </label>

                  {newImageFiles.length > 0 && (
                    <div className="mt-3">
                      <div className="flex items-center justify-between mb-2">
                        <span className="text-xs text-zinc-600">{newImageFiles.length} photo(s) ready</span>
                        <button type="button" onClick={() => setNewImageFiles([])} className="text-xs text-red-600 hover:underline">
                          Clear all
                        </button>
                      </div>
                      <div className="grid grid-cols-4 sm:grid-cols-5 gap-2">
                        {newImageFiles.map((f, i) => (
                          <div key={i} className="relative group aspect-square">
                            <img src={URL.createObjectURL(f)} className="w-full h-full object-cover rounded-xl border" alt={f.name} />
                            <button
                              type="button"
                              onClick={() => setNewImageFiles((prev) => prev.filter((_, idx) => idx !== i))}
                              className="absolute -top-1.5 -right-1.5 w-5 h-5 rounded-full bg-red-600 text-white text-xs flex items-center justify-center shadow opacity-0 group-hover:opacity-100 transition"
                            >
                              ×
                            </button>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              </div>

              <button
                type="submit"
                disabled={creating || !newName.trim() || newImageFiles.length === 0}
                className="px-8 py-3 bg-zinc-900 text-white rounded-2xl font-medium disabled:opacity-40 hover:bg-black transition"
              >
                {creating ? 'Enrolling…' : 'Enroll person'}
              </button>
            </form>
          </div>

          {/* People grid */}
          <div className="text-sm font-medium mb-3 text-zinc-600">Known people ({people.length})</div>
          {people.length === 0 ? (
            <div className="border border-dashed rounded-2xl p-10 text-center text-zinc-500">
              No people enrolled yet. Add someone above to get started.
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
              {people.map((p) => {
                const photos = photosByPerson[p.id] || []
                return (
                  <div key={p.id} className="bg-white border rounded-3xl p-5 flex flex-col shadow-sm">
                    <div className="flex items-start gap-3">
                      <div className="w-14 h-14 rounded-2xl bg-zinc-100 overflow-hidden flex-shrink-0 flex items-center justify-center text-xl text-zinc-400">
                        {photos[0] ? (
                          <img src={photos[0].url} className="w-full h-full object-cover" alt={p.name} />
                        ) : (
                          p.name.charAt(0).toUpperCase()
                        )}
                      </div>
                      <div className="flex-1 min-w-0">
                        <div className="font-semibold text-lg leading-tight truncate">{p.name}</div>
                        <div className="text-xs text-zinc-500">
                          {p.photo_count} photo{p.photo_count === 1 ? '' : 's'}
                        </div>
                      </div>
                    </div>

                    {photos.length > 1 && (
                      <div className="flex gap-1.5 mt-3 overflow-x-auto">
                        {photos.slice(0, 6).map((ph) => (
                          <img key={ph.url} src={ph.url} className="w-11 h-11 rounded-lg object-cover border flex-shrink-0" alt="" />
                        ))}
                      </div>
                    )}

                    {p.details && <div className="mt-3 text-sm text-zinc-700 whitespace-pre-wrap line-clamp-4">{p.details}</div>}

                    <div className="flex gap-2 mt-4">
                      <button onClick={() => startEdit(p)} className="flex-1 text-sm py-2 rounded-xl border hover:bg-zinc-50 transition">
                        Edit
                      </button>
                      <label className="flex-1 text-sm py-2 rounded-xl border hover:bg-zinc-50 transition text-center cursor-pointer">
                        + Photos
                        <input
                          type="file"
                          multiple
                          accept="image/*"
                          className="hidden"
                          onChange={(e) => {
                            if (e.target.files?.length) addPhotosToPerson(p, e.target.files)
                            e.target.value = ''
                          }}
                        />
                      </label>
                      <button
                        onClick={() => deletePerson(p.id, p.name)}
                        className="px-3 text-sm py-2 rounded-xl border border-red-200 text-red-600 hover:bg-red-50 transition"
                      >
                        Delete
                      </button>
                    </div>
                  </div>
                )
              })}
            </div>
          )}
        </section>

        {/* Edit modal */}
        {editingPerson && (
          <div className="fixed inset-0 bg-black/40 flex items-center justify-center z-50 p-4" onClick={() => setEditingPerson(null)}>
            <div className="bg-white rounded-3xl p-6 w-full max-w-md shadow-xl" onClick={(e) => e.stopPropagation()}>
              <div className="font-semibold text-lg mb-4">Edit {editingPerson.name}</div>
              <input className="w-full border rounded-2xl px-4 py-2.5 mb-3 focus:outline-none focus:ring-2 focus:ring-zinc-900" value={editName} onChange={(e) => setEditName(e.target.value)} />
              <textarea className="w-full border rounded-2xl px-4 py-2.5 mb-4 min-h-[100px] focus:outline-none focus:ring-2 focus:ring-zinc-900" value={editDetails} onChange={(e) => setEditDetails(e.target.value)} />
              <div className="flex gap-3">
                <button onClick={() => setEditingPerson(null)} className="flex-1 py-2.5 rounded-2xl border hover:bg-zinc-50">Cancel</button>
                <button onClick={saveEdit} disabled={savingEdit} className="flex-1 py-2.5 rounded-2xl bg-zinc-900 text-white disabled:opacity-50">
                  {savingEdit ? 'Saving…' : 'Save changes'}
                </button>
              </div>
            </div>
          </div>
        )}

        {/* ==================== RECOGNITION TESTER ==================== */}
        <section>
          <div className="mb-4">
            <h2 className="text-xl font-semibold tracking-tight">Recognition tester</h2>
            <p className="text-sm text-zinc-500">Try the exact pipeline the glasses use. See bounding boxes, names, and confidence.</p>
          </div>

          <div className="bg-white rounded-3xl border overflow-hidden shadow-sm">
            <div className="flex flex-wrap items-center gap-2 border-b px-5 pt-4 pb-3 bg-zinc-50">
              {(['photo', 'camera', 'video'] as const).map((mode) => (
                <button
                  key={mode}
                  onClick={() => {
                    setActiveTestMode(mode)
                    clearTestState()
                    if (mode !== 'camera') stopCamera()
                  }}
                  className={`px-4 py-1.5 text-sm rounded-xl font-medium transition ${
                    activeTestMode === mode ? 'bg-zinc-900 text-white' : 'bg-white border hover:bg-zinc-100'
                  }`}
                >
                  {mode === 'camera' && '📷 Live camera'}
                  {mode === 'photo' && '🖼️ Upload photo'}
                  {mode === 'video' && '🎞️ Video file'}
                </button>
              ))}

              <div className="flex-1" />

              <div className="flex items-center gap-3 text-sm">
                <span className="text-zinc-500">Min confidence</span>
                <input type="range" min={0.4} max={0.9} step={0.01} value={minConfidence} onChange={(e) => setMinConfidence(parseFloat(e.target.value))} className="w-36 accent-zinc-900" />
                <span className="font-mono w-10 tabular-nums">{(minConfidence * 100).toFixed(0)}%</span>
                {lastBase64 && (
                  <button onClick={reRunWithThreshold} className="text-xs px-3 py-1 rounded-lg border hover:bg-white">
                    Re-run
                  </button>
                )}
              </div>
            </div>

            <div className="p-6 space-y-5">
              {activeTestMode === 'camera' && (
                <div>
                  <div className="flex gap-3 mb-4">
                    {!isCameraActive ? (
                      <button onClick={startCamera} className="px-6 py-2 bg-zinc-900 text-white rounded-2xl">Start camera</button>
                    ) : (
                      <>
                        <button onClick={captureAndIdentifyFromCamera} disabled={testing} className="px-6 py-2 bg-emerald-600 text-white rounded-2xl disabled:opacity-60">
                          {testing ? 'Identifying…' : 'Capture & identify'}
                        </button>
                        <button onClick={stopCamera} className="px-5 py-2 rounded-2xl border">Stop camera</button>
                      </>
                    )}
                  </div>
                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
                    <video ref={videoRef} autoPlay playsInline className="w-full rounded-2xl bg-black shadow" style={{ maxHeight: 420 }} />
                    <canvas ref={resultCanvasRef} className="w-full rounded-2xl border bg-zinc-950" style={{ maxHeight: 420 }} />
                  </div>
                </div>
              )}

              {activeTestMode === 'photo' && (
                <div className="space-y-4">
                  <input type="file" accept="image/*" onChange={handlePhotoUpload} className="block w-full text-sm file:rounded-xl file:border-0 file:bg-zinc-900 file:text-white file:px-5 file:py-2 file:mr-4 hover:file:bg-black" />
                  {uploadedImage && (
                    <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
                      <img src={uploadedImage} className="rounded-2xl max-h-[420px] w-auto shadow" alt="Uploaded" />
                      <canvas ref={resultCanvasRef} className="w-full rounded-2xl border bg-zinc-950" style={{ maxHeight: 420 }} />
                    </div>
                  )}
                  <button onClick={identifyUploadedPhoto} disabled={!uploadedImage || testing} className="px-8 py-2.5 bg-zinc-900 text-white rounded-2xl disabled:opacity-40">
                    {testing ? 'Identifying…' : 'Identify & tag'}
                  </button>
                </div>
              )}

              {activeTestMode === 'video' && (
                <div className="space-y-4">
                  <input type="file" accept="video/*" onChange={handleVideoUpload} className="block w-full text-sm file:rounded-xl file:border-0 file:bg-zinc-900 file:text-white file:px-5 file:py-2 file:mr-4 hover:file:bg-black" />
                  {uploadedVideo && (
                    <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
                      <div>
                        <video ref={videoUploadRef} src={uploadedVideo} controls className="w-full rounded-2xl bg-black" style={{ maxHeight: 420 }} />
                        <button onClick={identifyCurrentVideoFrame} disabled={testing} className="mt-3 px-6 py-2 bg-emerald-600 text-white rounded-2xl disabled:opacity-60">
                          {testing ? 'Identifying…' : 'Identify current frame'}
                        </button>
                      </div>
                      <canvas ref={resultCanvasRef} className="w-full rounded-2xl border bg-zinc-950" style={{ maxHeight: 420 }} />
                    </div>
                  )}
                </div>
              )}

              {testResult && (
                <div className="pt-4 border-t">
                  <div className="flex items-center gap-3 mb-3">
                    <span className="uppercase text-xs tracking-widest text-zinc-500">Results</span>
                    {testResult.processing_ms != null && <span className="text-xs text-zinc-400">{testResult.processing_ms.toFixed(0)} ms</span>}
                  </div>
                  {testResult.no_match || testResult.matches.length === 0 ? (
                    <div className="text-amber-600">No confident match above {(minConfidence * 100).toFixed(0)}%.</div>
                  ) : (
                    <div className="space-y-3">
                      {testResult.matches.map((m, i) => (
                        <div key={i} className="flex gap-4 bg-zinc-50 border rounded-2xl p-4">
                          <div className="font-mono text-3xl text-emerald-600 font-semibold w-20 tabular-nums">{(m.confidence * 100).toFixed(0)}%</div>
                          <div className="flex-1">
                            <div className="font-semibold text-lg">{m.name}</div>
                            {m.details && <div className="text-zinc-600 whitespace-pre-wrap text-[15px]">{m.details}</div>}
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        </section>

        <footer className="text-center text-[11px] text-zinc-400 pt-4">
          Modular core in <span className="font-mono">recognition/</span>. This tester hits the same <code>/v1/identify</code> endpoint the glasses call.
        </footer>
      </div>
    </div>
  )
}

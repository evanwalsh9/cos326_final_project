module F = Formula
module Pcset = Music.Pcset


type t = { solver : F.solver; chord_solver : F.solver }

let sounding (p : Music.Pc.t) : F.formula =
  F.bool_const (Printf.sprintf "n%d" (Music.Pc.to_int p))

let create (key : Music.key) : t =
  let all_notes = List.init 12 Music.Pc.of_int in
  let outside_key = List.filter (fun p -> not (Music.in_key key p)) all_notes in
  let only notes =                       (* every note outside [notes] is silent *)
    let silent = List.filter (fun p -> not (List.mem p notes)) all_notes in
    F.ands (List.map (fun p -> F.not (sounding p)) silent) in
  let tonic = key.Music.tonic in
  let other_mode =
    match key.Music.mode with
    | Music.Major -> Music.Minor
    | Music.Minor -> Music.Major in
  let parallel = { key with Music.mode = other_mode } in
  let harmonic_minor =
    match key.Music.mode with
    | Music.Minor -> [ List.map (Music.Pc.add tonic) [ 0; 2; 3; 5; 7; 8; 11 ] ]
    | Music.Major -> [] in
  let non_tonic = List.filter (fun r -> r <> tonic) (Music.scale key) in
  let secondary_dominants =
    List.map
      (fun r ->
        let d = Music.Pc.add r 7 in
        List.map (Music.Pc.add d) [ 0; 4; 7; 10 ])
      non_tonic in

  (* create two solvers:
      - solver: represents Theorem 1, checking to see if the active note is not outside
        a reference key
      - chord_solver: represents Theorem 2, which checks to see if the chord is diatonic,
        or an allowed outside chord (secondary dominants + parallel modes)
  *)
  let contexts =
    Music.scale key :: Music.scale parallel :: harmonic_minor @ secondary_dominants in
  { solver = F.solver (List.map (fun p -> F.not (sounding p)) outside_key);
    chord_solver = F.solver [ F.ors (List.map only contexts) ] }

let chord_ok t notes =
  match F.check_assuming t.chord_solver
          (List.map sounding (Pcset.to_list notes)) with
  | F.Conflict _ -> false
  | F.Consistent | F.Gave_up -> true

let breaks_rules t p =
  match F.check_assuming t.solver [ sounding p ] with
  | F.Conflict _ -> true
  | F.Consistent | F.Gave_up -> false

let violators t heard =
  Pcset.of_list (List.filter (breaks_rules t) (Pcset.to_list heard))

module Monitor = struct
  type check = t

  type t = {
    check : check;
    confirm : int;
    mutable reported : Pcset.t;    
    mutable candidate : Pcset.t;  
    mutable streak : int;          
  }

  let create ~confirm check =
    { check; confirm; reported = Pcset.empty; candidate = Pcset.empty; streak = 0 }

  let step m (frame : Music.frame) =
    let bad = violators m.check frame.notes in
    if Pcset.equal bad m.candidate then m.streak <- m.streak + 1
    else (m.candidate <- bad; m.streak <- 1);
    if m.streak < m.confirm then []
    else begin
      let fresh = Pcset.diff bad m.reported in
      m.reported <- bad;
      Pcset.to_list fresh
    end
end

type heard = Note of Music.Pc.t | Chord of string * Pcset.t

module Attack = struct
  type check = t
  type t = {
    check : check;
    confirm : int;
    mutable current : heard option;   (* already announced *)
    mutable cand : heard option;      (* what the last few frames agree on *)
    mutable streak : int;
  }

  let create ~confirm check =
    { check; confirm; current = None; cand = None; streak = 0 }

  let heard (frame : Music.frame) =
    match frame.chord, Pcset.to_list frame.notes with
    | Some name, _ :: _ -> Some (Chord (name, frame.notes))
    | _, p :: _ -> Some (Note p)
    | _, [] -> None

  (* Returns Some (what, ok) once per attack; ok = SAT. *)
  let step a frame =
    let h = heard frame in
    if h <> a.cand then (a.cand <- h; a.streak <- 1)
    else a.streak <- a.streak + 1;
    if h = None && a.streak >= a.confirm then a.current <- None;  (* silence re-arms *)
    match h with
    | Some x when a.streak >= a.confirm && a.current <> Some x ->
        a.current <- Some x;
        let ok =
          match x with
          | Note p -> not (breaks_rules a.check p)
          | Chord (_, notes) -> chord_ok a.check notes in
        Some (x, ok)
    | _ -> None
end
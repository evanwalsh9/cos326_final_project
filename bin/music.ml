module Pc = struct
  type t = int

  let of_int n = ((n mod 12) + 12) mod 12
  let to_int p = p
  let add p n = of_int (p + n)
  let interval a b = of_int (b - a)

  let labels =
    [| "C"; "Db"; "D"; "Eb"; "E"; "F"; "Gb"; "G"; "Ab"; "A"; "Bb"; "B" |]

  let name p = labels.(p)
  let equal = Int.equal
  let compare = Int.compare
end

module Pcset = struct
  type t = int

  let empty = 0
  let is_empty s = s = 0
  let mem p s = s land (1 lsl p) <> 0
  let add p s = s lor (1 lsl p)
  let of_list = List.fold_left (fun s p -> add p s) empty
  let to_list s = List.filter (fun p -> mem p s) (List.init 12 Fun.id)
  let union = ( lor )
  let inter = ( land )
  let diff a b = a land lnot b
  let equal = Int.equal
end

(* ---- keys ---------------------------------------------------------- *)

type mode = Major | Minor
type key = { tonic : Pc.t; mode : mode }

let intervals = function
  | Major -> [ 0; 2; 4; 5; 7; 9; 11 ]
  | Minor -> [ 0; 2; 3; 5; 7; 8; 10 ]

let scale k = List.map (Pc.add k.tonic) (intervals k.mode)
let in_key k p = List.mem p (scale k)

let mode_name = function Major -> "major" | Minor -> "minor"
let key_name k = Pc.name k.tonic ^ " " ^ mode_name k.mode

let key_of_string (s : string) : (key, string) result =
  let s = String.trim s in
  if s = "" then Error "empty key"
  else
    match Char.uppercase_ascii s.[0] with       (* sanitize chord letter input*)
    | ('C' | 'D' | 'E' | 'F' | 'G' | 'A' | 'B') as letter ->
        let base =
          match letter with
          | 'C' -> 0 
          | 'D' -> 2 
          | 'E' -> 4 
          | 'F' -> 5
          | 'G' -> 7 
          | 'A' -> 9 
          | _ -> 11 in
        let rest_from i = String.sub s i (String.length s - i) in
        let acc, rest =
          if String.length s > 1 && s.[1] = '#' then (1, rest_from 2)
          else if String.length s > 1 && s.[1] = 'b' then (-1, rest_from 2)
          else (0, rest_from 1) in
        (match String.lowercase_ascii (String.trim rest) with
         | "" | "maj" | "major" -> Ok { tonic = Pc.of_int (base + acc); mode = Major }
         | "m" | "min" | "minor" -> Ok { tonic = Pc.of_int (base + acc); mode = Minor }
         | other -> Error ("please enter a valid mode: " ^ other))
    | _ -> Error ("not a note name: " ^ s)

(* ---- naming an out-of-key note ------------------------------------- *)

type direction = Raised | Flattened
type alteration = { degree : int; direction : direction; semitones : int }

let altered_degree mode offset =
  match mode, offset with
  | Major, 1 -> Some (2, Flattened) 
  | Major, 3 -> Some (3, Flattened)
  | Major, 6 -> Some (4, Raised)    
  | Major, 8 -> Some (6, Flattened)
  | Major, 10 -> Some (7, Flattened)
  | Minor, 1 -> Some (2, Flattened) 
  | Minor, 4 -> Some (3, Raised)
  | Minor, 6 -> Some (5, Flattened) 
  | Minor, 9 -> Some (6, Raised)
  | Minor, 11 -> Some (7, Raised)
  | _ -> None

let alteration key p =
  match altered_degree key.mode (Pc.interval key.tonic p) with
  | None -> None
  | Some (degree, direction) ->
      let degree_pc = Pc.add key.tonic (List.nth (intervals key.mode) (degree - 1)) in
      let up = Pc.interval degree_pc p in
      Some { degree; direction; semitones = min up (12 - up) }

let ordinal = [| ""; "1st"; "2nd"; "3rd"; "4th"; "5th"; "6th"; "7th" |]

let describe key p =
  match alteration key p with
  | None -> Pc.name p ^ ": in key"
  | Some a ->
      Printf.sprintf "%s: %s %s by %d semitone" (Pc.name p)
        (match a.direction with Raised -> "raised" | Flattened -> "flattened")
        ordinal.(a.degree) a.semitones

(* ---- frames -------------------------------------------------------- *)

type frame = { time : float; notes : Pcset.t; chord : string option }

let parse_frame line =
  let tokens = List.filter (fun s -> s <> "") (String.split_on_char ' ' (String.trim line)) in
  match tokens with
  | [] -> None
  | t :: rest ->
      (match float_of_string_opt t with
       | None -> None
       | Some time ->
          let nums = List.filter_map int_of_string_opt rest in
          let valid = List.filter (fun p -> p >= 0 && p < 12) nums in
          let notes = Pcset.of_list (List.map Pc.of_int valid) in
          let chord = List.find_opt (fun s -> int_of_string_opt s = None) rest in
          Some { time; notes; chord })
(* Usage: python listen_notes.py DEVICE | ./main.exe E major *)

let read_key () =
  let args = List.tl (Array.to_list Sys.argv) in
  let s =
    if args <> [] then String.concat " " args
    else begin
      prerr_string "key (e.g. E major): ";
      flush stderr;
      input_line stdin
    end in
  Music.key_of_string s

let () =
  match read_key () with
  | Error e -> prerr_endline e; exit 1
  | Ok key ->
      let checker = Keycheck.create key in
      let att = Keycheck.Attack.create ~confirm:3 checker in
      let key_name = Music.key_name key in
      prerr_endline ("listening in " ^ key_name);
      List.iter
        (fun p ->
          prerr_string (Music.Pc.name p);
          prerr_string " ")
        (Music.scale key) ;
        prerr_newline ();
      (try
         while true do
           let line = input_line stdin in
           match Music.parse_frame line with
           | None -> ()
           | Some frame ->
               (match Keycheck.Attack.step att frame with
                  | None -> ()
                  | Some (Keycheck.Note p, true) ->
                      Printf.printf "%6.2fs  SAT    %s\n%!" frame.time (Music.Pc.name p)
                  | Some (Keycheck.Note p, false) ->
                      Printf.printf "%6.2fs  UNSAT  out of %s -> %s\n%!"
                        frame.time (Music.key_name key) (Music.describe key p)
                  | Some (Keycheck.Chord (name, _), true) ->
                      Printf.printf "%6.2fs  SAT    %s\n%!" frame.time name
                  | Some (Keycheck.Chord (name, _), false) ->
                      Printf.printf "%6.2fs  UNSAT  out of %s -> %s\n%!"
                        frame.time (Music.key_name key) name)
         done
       with End_of_file -> ())